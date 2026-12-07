#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AEF 数据处理：解码 → 按窗裁切 → 滑窗增强 → 标准化 → 训练集

处理链说明
    1) 解码
       AEF 原始值为 int8 编码，必须先掩膜再解码：
           有效值 = sign(q) * (q / 127.5) ** 2
           任一波段 = -128  → 该像元 64 维全部作废
       顺序不能反：若先解码再掩膜，-128 会被解成约 +1.008 的正常数值。

    2) 按窗裁切
       读取 data/aligned_existing/<domain>/window_grids.json 中每窗的内部网格，
       直接取 AEF 对应行列，不做任何重采样。

    3) 滑窗增强
       以每个标注窗为中心，按 stride 滑出多个 patch：
         · patch = 64×64（中心 32×32 有标签，外围 16 像元仅提供上下文）
         · 标签只在中心 32×32 内有效，其余为 255
         · 同一窗产生的多个 patch 共享 block_id，供空间分组交叉验证使用

    4) 标准化
       逐通道均值/方差 **只用五华训练窗** 计算，冻结后应用于云龙。
       绝不可合并两区统计量，否则目标域信息泄漏进训练，零样本结论失效。

产物
    data/dataset/aef/{domain}_patches.npz
        feat  float32 [N,64,64,64]
        label uint8   [N,64,64]   0/1/255
        valid bool    [N,64,64]
        block  int32  [N]         空间块 ID（=窗口序号）
    data/dataset/aef/norm_stats.json
    data/dataset/aef/build_log.json

用法
    python scripts/local/06_build_aef_dataset.py --domain all
    python scripts/local/06_build_aef_dataset.py --domain wuhua --stride 8
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"
GRIDS = DATA / "aligned_existing"
LABELS = DATA / "label" / "Annotations"
OUT = DATA / "dataset" / "aef"

AEF_RES = 10.0
NODATA_RAW = -128
DECODE_SCALE = 127.5

AEF_TIF = {
    "wuhua": DATA / "aef/2024/48N/aef_2024_wuhua_mosaic.tif",
    "yunlong": DATA / "aef/2024/50N/xjfj00v47wpupxe7y-0000000000-0000000000.tif",
}

PATCH = 64          # 输出 patch 边长
CORE = 32           # 标注窗边长（有标签区域）
PAD = (PATCH - CORE) // 2


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================
# ① 解码
# ============================================================

def decode_raw(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    int8 原始编码 → float32 嵌入值。

    返回 (decoded[C,H,W] float32, valid[H,W] bool)
    """
    valid = ~(raw == NODATA_RAW).any(axis=0)
    q = raw.astype(np.float32)
    dec = np.sign(q) * (q / np.float32(DECODE_SCALE)) ** 2
    # 无效像元明确置 0，避免残留解码值污染
    dec[:, ~valid] = 0.0
    return dec, valid


# ============================================================
# ② 标签栅格化
# ============================================================

def poly_area(pts) -> float:
    if len(pts) < 3:
        return 0.0
    a = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def rasterize_core(shapes, grid, core: int = CORE, min_ratio: float = 0.3) -> np.ndarray:
    """
    把标注多边形栅格化到 core×core 的 10 m 网格。

    规则：像元被建筑覆盖 ≥ min_ratio 记 1，否则 0。
    覆盖比例用「像元四角采样」近似，比中心判定更贴近面积占比。
    """
    nrow, ncol = grid["grid_shape"]
    ix0, iy0, ix1, iy1 = grid["grid_in_image_px"]
    sx = (ix1 - ix0) / ncol
    sy = (iy1 - iy0) / nrow

    core_lab = np.zeros((nrow, ncol), dtype=np.uint8)
    cover = np.zeros((nrow, ncol), dtype=np.float32)

    for s in shapes:
        if s.get("label") != "building":
            continue
        pts = s.get("points") or []
        if len(pts) < 3:
            continue
        poly = np.array([[(p[0] - ix0) / sx, (p[1] - iy0) / sy] for p in pts])

        x0p, y0p = poly[:, 0].min(), poly[:, 1].min()
        x1p, y1p = poly[:, 0].max(), poly[:, 1].max()
        c0, c1 = int(max(0, math.floor(x0p))), int(min(ncol, math.ceil(x1p) + 1))
        r0, r1 = int(max(0, math.floor(y0p))), int(min(nrow, math.ceil(y1p) + 1))
        if c1 <= c0 or r1 <= r0:
            continue

        # 每像元取 3×3 采样点
        offs = np.linspace(0.15, 0.85, 3)
        for r in range(r0, r1):
            for c in range(c0, c1):
                hit = 0
                for dy in offs:
                    for dx in offs:
                        if _pip(poly, c + dx, r + dy):
                            hit += 1
                if hit:
                    cover[r, c] = max(cover[r, c], hit / 9.0)

    core_lab[cover >= min_ratio] = 1
    return core_lab


def _pip(poly: np.ndarray, x: float, y: float) -> bool:
    """射线法判断点是否在多边形内。"""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and \
                (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


# ============================================================
# ③ AEF 读取
# ============================================================

def read_window(domain: str, grid: dict, grow: int) -> tuple[np.ndarray, np.ndarray]:
    """
    读取标注窗周围各扩 grow 像元的 AEF 原始值。

    返回 (raw[C,H,W] int8, valid[H,W] bool)
    """
    import rasterio
    from rasterio.windows import Window

    ncol, nrow = grid["grid_shape"]
    a, _, gx0, _, e, gy1 = grid["grid_transform"]

    cx = gx0 + ncol * AEF_RES / 2.0
    cy = gy1 - nrow * AEF_RES / 2.0
    size = max(ncol, nrow) + 2 * grow
    ox = cx - size * AEF_RES / 2.0
    oy = cy + size * AEF_RES / 2.0

    with rasterio.open(AEF_TIF[domain]) as ds:
        tf = ds.transform
        c = int(round((ox - tf.c) / tf.a))
        r = int(round((oy - tf.f) / tf.e))
        raw = ds.read(window=Window(c, r, size, size),
                      boundless=True, fill_value=NODATA_RAW)

    if raw.shape[1] != size or raw.shape[2] != size:
        buf = np.full((raw.shape[0], size, size), NODATA_RAW, dtype=np.int8)
        buf[:, :raw.shape[1], :raw.shape[2]] = raw
        raw = buf
    return raw


def make_patches(domain: str, grid: dict, core_lab: np.ndarray,
                 stride: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    以标注窗为中心做滑窗，产出多个 PATCH×PATCH 样本。

    滑窗方式：在标注窗内平移采样中心，最多偏移 ±(CORE/2 - stride) 像元。
    每次偏移都保证中心 CORE 区域完全落在标注有效范围内。
    """
    nrow, ncol = grid["grid_shape"]
    max_shift = max(0, (CORE - stride) // 2)
    shifts = list(range(-max_shift, max_shift + 1, max(1, stride)))
    if max_shift == 0:
        shifts = [0]

    # 一次多读一圈，覆盖所有偏移
    grow = PAD + max_shift + 2
    raw = read_window(domain, grid, grow)
    dec, valid = decode_raw(raw)

    size_h, size_w = valid.shape
    center_r, center_c = size_h // 2, size_w // 2

    out = []
    for dr in shifts:
        for dc in shifts:
            r0 = center_r - CORE // 2 + dr - PAD
            c0 = center_c - CORE // 2 + dc - PAD
            r1, c1 = r0 + PATCH, c0 + PATCH
            if r0 < 0 or c0 < 0 or r1 > size_h or c1 > size_w:
                continue

            feat = np.moveaxis(dec[:, r0:r1, c0:c1], 0, -1).astype(np.float32)
            vmask = valid[r0:r1, c0:c1]

            lab = np.full((PATCH, PATCH), 255, dtype=np.uint8)
            # 中心 CORE 区域写入标签（考虑偏移）
            sr0 = dr + PAD
            sc0 = dc + PAD
            lab[sr0:sr0 + nrow, sc0:sc0 + ncol] = core_lab
            out.append((feat, lab, vmask))
    return out


# ============================================================
# 主流程
# ============================================================

def load_label_shapes(domain: str, wid: str) -> list[dict] | None:
    p = LABELS / domain / f"{wid}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return d.get("shapes", [])


def build_domain(domain: str, stride: int, min_building_px: int,
                 max_empty: int) -> dict:
    gfile = GRIDS / domain / "window_grids.json"
    if not gfile.exists():
        raise SystemExit(f"缺少 {gfile}")
    grids = json.loads(gfile.read_text(encoding="utf-8"))

    feats, labels, valids, ids, blocks = [], [], [], [], []
    used, skipped = [], []
    empty_kept = 0

    for bi, g in enumerate(grids):
        wid = g["id"]
        shapes = load_label_shapes(domain, wid)
        if shapes is None:
            skipped.append({"id": wid, "reason": "无标注文件"})
            continue

        core_lab = rasterize_core(shapes, g)
        nb = int((core_lab == 1).sum())

        if nb < min_building_px:
            # 空窗或极少建筑：限量保留作负样本
            if nb == 0 and empty_kept >= max_empty:
                skipped.append({"id": wid, "reason": "空窗超额", "building_px": 0})
                continue
            if nb == 0:
                empty_kept += 1

        patches = make_patches(domain, g, core_lab, stride)
        for feat, lab, vmask in patches:
            feats.append(feat); labels.append(lab); valids.append(vmask)
            ids.append(wid); blocks.append(bi)

        used.append({"id": wid, "building_px": nb, "patches": len(patches)})

    if not feats:
        raise SystemExit(f"{domain} 未产生任何 patch")

    arr_feat = np.stack(feats)
    arr_lab = np.stack(labels)
    arr_val = np.stack(valids)
    arr_blk = np.array(blocks, dtype=np.int32)
    arr_id = np.array(ids)

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{domain}_patches.npz",
                        feat=arr_feat, label=arr_lab, valid=arr_val,
                        block=arr_blk, ids=arr_id)

    return {
        "domain": domain,
        "patch": PATCH, "core": CORE, "stride": stride,
        "n_patches": len(arr_feat),
        "n_windows_used": len(used),
        "n_windows_skipped": len(skipped),
        "shape_feat": list(arr_feat.shape),
        "building_ratio_core": float(
            (arr_lab == 1).sum() / max(1, ((arr_lab != 255)).sum())),
        "used": used, "skipped": skipped,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="构建 AEF 训练数据集")
    ap.add_argument("--domain", choices=["wuhua", "yunlong", "all"], default="all")
    ap.add_argument("--stride", type=int, default=8, help="滑窗步长（像元）")
    ap.add_argument("--min-building-px", type=int, default=1)
    ap.add_argument("--max-empty", type=int, default=6, help="最多保留几个空窗作负样本")
    args = ap.parse_args()

    keys = ["wuhua", "yunlong"] if args.domain == "all" else [args.domain]

    log("=" * 66)
    log(f"AEF 数据处理   patch={PATCH} core={CORE} stride={args.stride}")
    log("=" * 66)

    logs = {}
    for k in keys:
        log(f"[{k}] 开始")
        r = build_domain(k, args.stride, args.min_building_px, args.max_empty)
        logs[k] = r
        log(f"  窗 {r['n_windows_used']} 个，patch {r['n_patches']} 个，"
            f"建筑像元占比 {r['building_ratio_core']*100:.2f}%")
        log(f"  feat {r['shape_feat']}")

    # 标准化：只用五华训练 patch
    if "wuhua" in logs:
        d = np.load(OUT / "wuhua_patches.npz", allow_pickle=False)
        feat, valid = d["feat"], d["valid"]
        m = valid[..., None]
        n = max(1, int(m.sum()))
        mean = (feat * m).sum(axis=(0, 1, 2)) / n
        var = (((feat - mean) ** 2) * m).sum(axis=(0, 1, 2)) / n
        std = np.sqrt(var)
        std[std < 1e-6] = 1.0
        stats = {"mean": mean.tolist(), "std": std.tolist(),
                 "source": "wuhua training patches only",
                 "n_valid_pixels": n}
        (OUT / "norm_stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"标准化统计量（仅五华）：mean 范围 "
            f"[{mean.min():.4f}, {mean.max():.4f}]，"
            f"std 范围 [{std.min():.4f}, {std.max():.4f}]")

    (OUT / "build_log.json").write_text(
        json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")

    log("-" * 66)
    log(f"产物目录 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
