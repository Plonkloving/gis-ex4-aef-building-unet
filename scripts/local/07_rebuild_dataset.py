#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用已栅格化的 U-Net 标签重建训练数据集

数据来源
    data/label/unet_labels/<domain>/<wid>_label.png   0/1 标签（32×31 或 32×32）
    data/aligned_existing/<domain>/window_grids.json  每窗的 AEF 网格定义
    data/aef/2024/...                                  AEF 原始瓦片或拼接

构建流程
    1) 解码 AEF：先掩膜 -128，再 sign(q) * (q/127.5)^2
    2) 由标注网格左上角确定 AEF 源栅格的整数行列
    3) 按 stride 滑窗，用绝对行列求标签和 patch 的交集，窗外及无效位置标 255
    4) 每个标注窗产出多个 patch，共享 block_id

产物
    <out-dir>/<domain>_patches.npz
        feat  float32 [N,P,P,64]
        label uint8   [N,P,P]   0/1/255
        valid bool    [N,P,P]
        block int32   [N]         空间块（=窗口序号）
        ids   str     [N]
        row, col int32 [N]        patch 左上角在 AEF 源栅格中的行列
    <out-dir>/build_report.json
    默认目录另保留旧流程使用的五华全量归一化文件，自定义目录由训练阶段计算归一化。

用法
    python scripts/local/07_rebuild_dataset.py --domain wuhua
    python scripts/local/07_rebuild_dataset.py --domain all --stride 8
    python scripts/local/07_rebuild_dataset.py --domain wuhua --patch-size 32 --stride 4 --out-dir data/dataset/aef_v12_aligned
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"

GRIDS = DATA / "aligned_existing"
LABELS = DATA / "label" / "unet_labels"
OUT = DATA / "dataset" / "aef"

NODATA_RAW = -128
DECODE_SCALE = 127.5

AEF_TIF = {
    "wuhua": DATA / "aef/2024/48N/aef_2024_wuhua_mosaic.tif",
    "yunlong": DATA / "aef/2024/50N/xjfj00v47wpupxe7y-0000000000-0000000000.tif",
}

PATCH = 64
CORE = 32


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================
# 解码
# ============================================================

def decode_raw(raw: np.ndarray):
    """
    int8 编码 → float32 嵌入值。

    顺序关键：先判 -128（任一波段即整像元无效），再解码。
    若先解码，-128 会变成约 -1.008 的数值，污染训练。
    """
    valid = ~(raw == NODATA_RAW).any(axis=0)
    q = raw.astype(np.float32)
    dec = np.sign(q) * (q / np.float32(DECODE_SCALE)) ** 2
    dec[:, ~valid] = 0.0
    return dec, valid


# ============================================================
# 读取
# ============================================================

def load_label(domain: str, wid: str):
    p = LABELS / domain / f"{wid}_label.png"
    if not p.exists():
        return None
    return np.array(Image.open(p))


# ============================================================
# 滑窗
# ============================================================

def make_patches(source, grid: dict, core_lab: np.ndarray, stride: int,
                 patch_size: int | None = None):
    """在同一整数栅格内读取特征和放置标签。"""
    ps = int(patch_size or PATCH)
    label_h, label_w = core_lab.shape
    if grid["grid_shape"] != [label_w, label_h]:
        raise ValueError(f"{grid['id']} 标签尺寸与 AEF 网格记录不符")

    label_transform = rasterio.Affine(*grid["grid_transform"])
    offset = ~source.transform * label_transform
    label_col, label_row = round(offset.c), round(offset.f)
    if (source.crs != grid["crs"]
            or not offset.almost_equals(rasterio.Affine.translation(label_col, label_row),
                                        precision=1e-6)):
        raise ValueError(f"{grid['id']} 标签网格与 AEF 源栅格未对齐")

    max_shift = max(0, (CORE - stride) // 2) // stride * stride
    shifts = range(-max_shift, max_shift + 1, stride)
    # 保留 32 像元核心区对应的滑窗起点，矩形标签按实际宽高贴入。
    start_row = label_row + CORE // 2 - ps // 2
    start_col = label_col + CORE // 2 - ps // 2
    read_row, read_col = start_row - max_shift, start_col - max_shift
    read_size = ps + 2 * max_shift
    raw = source.read(window=Window(read_col, read_row, read_size, read_size),
                      boundless=True, fill_value=NODATA_RAW)
    dec, valid = decode_raw(raw)

    out = []
    for dr in shifts:
        for dc in shifts:
            row, col = start_row + dr, start_col + dc
            rr, cc = row - read_row, col - read_col
            feat = np.moveaxis(dec[:, rr:rr + ps, cc:cc + ps], 0, -1)
            vmask = valid[rr:rr + ps, cc:cc + ps]

            # 在源栅格的行列坐标中求交，再分别转成两个数组的局部下标。
            lab = np.full((ps, ps), 255, dtype=np.uint8)
            row0, row1 = max(row, label_row), min(row + ps, label_row + label_h)
            col0, col1 = max(col, label_col), min(col + ps, label_col + label_w)
            if row0 < row1 and col0 < col1:
                lab[row0 - row:row1 - row, col0 - col:col1 - col] = core_lab[
                    row0 - label_row:row1 - label_row, col0 - label_col:col1 - label_col]
            lab[~vmask] = 255

            out.append((feat, lab, vmask, row, col))
    return out


# ============================================================
# 主流程
# ============================================================

def build_domain(domain: str, stride: int, min_building_px: int,
                 max_empty: int, patch_size: int | None = None,
                 out_dir: Path = OUT) -> dict:
    gfile = GRIDS / domain / "window_grids.json"
    if not gfile.exists():
        raise SystemExit(f"缺少 {gfile}")
    grids = json.loads(gfile.read_text(encoding="utf-8"))

    feats, labs, vals, ids, blocks, rows, cols = [], [], [], [], [], [], []
    used, skipped = [], []
    empty_kept = 0

    with rasterio.open(AEF_TIF[domain]) as source:
        for bi, g in enumerate(grids):
            wid = g["id"]
            core_lab = load_label(domain, wid)
            if core_lab is None:
                skipped.append({"id": wid, "reason": "无标签文件"})
                continue

            nb = int((core_lab == 1).sum())
            if nb < min_building_px:
                if nb == 0 and empty_kept >= max_empty:
                    skipped.append({"id": wid, "reason": "空窗超额"})
                    continue
                if nb == 0:
                    empty_kept += 1

            patches = make_patches(source, g, core_lab, stride, patch_size)
            for feat, lab, vmask, row, col in patches:
                feats.append(feat); labs.append(lab); vals.append(vmask)
                ids.append(wid); blocks.append(bi)
                rows.append(row); cols.append(col)

            used.append({"id": wid, "building_px": nb, "patches": len(patches)})

    if not feats:
        raise SystemExit(f"{domain} 未产生 patch")

    arr_feat = np.stack(feats)
    arr_lab = np.stack(labs)
    arr_val = np.stack(vals)
    arr_blk = np.array(blocks, dtype=np.int32)
    arr_id = np.array(ids)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{domain}_patches.npz",
                        feat=arr_feat, label=arr_lab, valid=arr_val,
                        block=arr_blk, ids=arr_id,
                        row=np.array(rows, dtype=np.int32),
                        col=np.array(cols, dtype=np.int32))

    valid_px = int((arr_lab != 255).sum())
    bld_px = int((arr_lab == 1).sum())
    return {
        "domain": domain,
        "patch": int(patch_size or PATCH), "core": CORE, "stride": stride,
        "n_patches": int(len(arr_feat)),
        "n_windows_used": len(used),
        "n_windows_skipped": len(skipped),
        "shape_feat": list(arr_feat.shape),
        "valid_label_px": valid_px,
        "building_px": bld_px,
        "building_ratio": round(bld_px / valid_px, 4) if valid_px else 0.0,
        "used": used,
        "skipped": skipped,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="重建 AEF 训练数据集")
    ap.add_argument("--domain", choices=["wuhua", "yunlong", "all"], default="wuhua")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--min-building-px", type=int, default=1)
    ap.add_argument("--max-empty", type=int, default=6)
    ap.add_argument("--patch-size", type=int, default=None,
                    help="输出边长，默认 64")
    ap.add_argument("--out-dir", type=Path, default=OUT,
                    help="输出目录，默认 data/dataset/aef")
    args = ap.parse_args()
    if args.stride <= 0 or (args.patch_size is not None and args.patch_size <= 0):
        ap.error("--stride 和 --patch-size 必须为正整数")
    out_dir = args.out_dir.resolve()

    keys = ["wuhua", "yunlong"] if args.domain == "all" else [args.domain]

    log("=" * 68)
    log(f"重建数据集   patch={args.patch_size or PATCH} core={CORE} stride={args.stride}")
    log("=" * 68)

    reports = {}
    for k in keys:
        log(f"[{k}] 构建中")
        r = build_domain(k, args.stride, args.min_building_px, args.max_empty,
                         args.patch_size, out_dir)
        reports[k] = r
        log(f"  窗 {r['n_windows_used']} 个 / 跳过 {r['n_windows_skipped']} 个")
        log(f"  patch {r['n_patches']} 个，shape {r['shape_feat']}")
        log(f"  建筑像元 {r['building_px']}/{r['valid_label_px']} "
            f"({r['building_ratio']*100:.2f}%)")

    # 旧目录的训练入口依赖归一化文件。自定义目录由训练阶段按拆分计算。
    if out_dir == OUT and "wuhua" in reports:
        d = np.load(out_dir / "wuhua_patches.npz", allow_pickle=True)
        feat, valid = d["feat"], d["valid"]
        m = valid[..., None]
        n = max(1, int(m.sum()))
        mean = (feat * m).sum(axis=(0, 1, 2)) / n
        var = (((feat - mean) ** 2) * m).sum(axis=(0, 1, 2)) / n
        std = np.sqrt(var)
        std[std < 1e-6] = 1.0
        (out_dir / "norm_stats.json").write_text(json.dumps({
            "mean": mean.tolist(),
            "std": std.tolist(),
            "source": "wuhua patches only (frozen for yunlong)",
            "n_valid_pixels": n,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"标准化统计量：mean [{mean.min():.4f}, {mean.max():.4f}]  "
            f"std [{std.min():.4f}, {std.max():.4f}]")

    (out_dir / "build_report.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")

    log("-" * 68)
    log(f"产物 {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
