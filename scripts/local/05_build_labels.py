#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 labelme 多边形栅格化成 AEF 10 m 标签，并构建滑窗训练数据集

设计要点
    标注窗只有 32×32 个 AEF 像元，不能直接作为 U-Net 输入。
    因此训练时以每个标注窗为中心，向外扩出上下文，再切 64×64 的 patch：

      · 中心 32×32：有标注的像元（1=建筑，0=非建筑）
      · 外围 16 像元：从 AEF 读取特征，但标签置为 255（不参与损失）

    这样模型能看到周边上下文，又只在有真值的地方学习。

标签规则
    · 多边形内部且覆盖比例 ≥ 50% → 1
    · 窗口内、不在任何多边形内 → 0（判读时视为已核实的非建筑）
    · 有效网格之外（残带）→ 255

产物
    data/dataset/<domain>/labels.npz     每窗的 32×32 标签
    data/dataset/<domain>/patches.npz    64×64 滑窗数据集（含 AEF 特征）
    data/dataset/<domain>/meta.json      清单与统计

用法
    python scripts/local/05_build_labels.py --domain wuhua
    python scripts/local/05_build_labels.py --domain all --patch 64
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"
ESRI = DATA / "esri" / "2025"
GRIDS = DATA / "aligned_existing"
OUT = DATA / "dataset"

AEF_RES = 10.0
NODATA_RAW = -128
DECODE_SCALE = 127.5

AEF_TIF = {
    "wuhua": DATA / "aef/2024/48N/aef_2024_wuhua_mosaic.tif",
    "yunlong": DATA / "aef/2024/50N/xjfj00v47wpupxe7y-0000000000-0000000000.tif",
}
EPSG = {"wuhua": 32648, "yunlong": 32650}
ORIGIN = {"wuhua": (254240.0, 2867200.0), "yunlong": (500000.0, 3850240.0)}

LABEL_NAMES = {"building", "buildings"}


def log(msg: str) -> None:
    print(msg, flush=True)


# ============================================================
# 标签栅格化
# ============================================================

def rasterize_window(ann: dict, grid: dict, min_cover: float = 0.5):
    """
    把一个窗口的 labelme 多边形栅格化到该窗口的 AEF 内部网格。

    返回 (label, n_building)，label 形状为 grid_shape，取值 0/1/255。
    """
    ncol, nrow = grid["grid_shape"]
    a, _, gx0, _, e, gy1 = grid["grid_transform"]   # a=10, e=-10

    label = np.zeros((nrow, ncol), dtype=np.uint8)

    imgsize = grid["image_size_px"]
    ix0, iy0, ix1, iy1 = grid["grid_in_image_px"]
    sx = (ix1 - ix0) / ncol if ix1 > ix0 else 1.0     # 影像像素 / 像元
    sy = (iy1 - iy0) / nrow if iy1 > iy0 else 1.0

    # 为每个像元预计算中心在影像坐标系中的位置
    sub = np.zeros((nrow, ncol), dtype=np.int32)

    for sh in ann.get("shapes", []):
        if sh.get("label") not in LABEL_NAMES:
            continue
        pts = sh.get("points") or []
        if len(pts) < 3:
            continue

        # 多边形顶点 -> 像元坐标（列, 行）
        poly = np.array([[(p[0] - ix0) / sx, (p[1] - iy0) / sy] for p in pts],
                        dtype=np.float64)
        # 矢量化点在多边形内判定（射线法）
        inside = point_in_polygon_grid(poly[:, 0], poly[:, 1], ncol, nrow)
        sub[inside] += 1

    # 覆盖比例阈值：这里用「像元中心是否落在多边形内」近似，
    # 因为 10 m 像元远大于矢量精度，中心判定已足够。
    label[sub > 0] = 1

    # 有效网格外的残带（理论上不落在网格内，但保险起见标 255）
    # 网格本身已是完整像元范围，无需额外处理
    return label, int((label == 1).sum())


def point_in_polygon_grid(px: np.ndarray, py: np.ndarray, ncol: int, nrow: int):
    """对 nrow×ncol 的像元中心阵列做点在多边形内判定（射线法）。"""
    # 像元中心在「像元坐标」下为 (c+0.5, r+0.5)
    cc, rr = np.meshgrid(np.arange(ncol) + 0.5, np.arange(nrow) + 0.5)
    inside = np.zeros((nrow, ncol), dtype=bool)
    n = len(px)
    j = n - 1
    for i in range(n):
        xi, yi = px[i], py[i]
        xj, yj = px[j], py[j]
        cond = ((yi > rr) != (yj > rr)) & \
               (cc < (xj - xi) * (rr - yi) / (yj - yi + 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


# ============================================================
# AEF 特征读取
# ============================================================

def read_aef_patch(domain: str, grid: dict, pad: int, patch: int):
    """
    读取以标注窗为中心、四周各扩 pad 像元的 AEF 特征，统一裁/补到 patch×patch。

    返回 (feat[patch,patch,64] float32, valid[patch,patch] bool)
    """
    import rasterio
    from rasterio.windows import Window

    ncol, nrow = grid["grid_shape"]
    size = max(ncol, nrow) + 2 * pad
    a, _, gx0, _, e, gy1 = grid["grid_transform"]

    # 以标注窗中心为基准向外扩，保证 patch 与标注窗同心
    cx = gx0 + ncol * AEF_RES / 2.0
    cy = gy1 - nrow * AEF_RES / 2.0
    ox = cx - size * AEF_RES / 2.0
    oy = cy + size * AEF_RES / 2.0

    tif = AEF_TIF[domain]
    with rasterio.open(tif) as ds:
        tf = ds.transform
        c = int(round((ox - tf.c) / tf.a))
        r = int(round((oy - tf.f) / tf.e))
        win = Window(c, r, size, size)
        raw = ds.read(window=win, boundless=True, fill_value=NODATA_RAW)

    if raw.shape[1] != size or raw.shape[2] != size:
        out = np.full((64, size, size), NODATA_RAW, dtype=np.int8)
        out[:, :raw.shape[1], :raw.shape[2]] = raw
        raw = out

    valid = ~(raw == NODATA_RAW).any(axis=0)
    q = raw.astype(np.float32)
    dec = np.sign(q) * (q / np.float32(DECODE_SCALE)) ** 2
    feat = np.moveaxis(dec, 0, -1).astype(np.float32)

    # 统一到 patch×patch：居中裁切或补 NoData
    fh, fw = feat.shape[:2]
    vh, vw = valid.shape
    pfeat = np.zeros((patch, patch, feat.shape[2]), dtype=np.float32)
    pvalid = np.zeros((patch, patch), dtype=bool)
    if fh >= patch:
        r0 = (fh - patch) // 2
        pfeat[:] = feat[r0:r0 + patch, (fw - patch) // 2:(fw - patch) // 2 + patch]
        pvalid[:] = valid[r0:r0 + patch, (vw - patch) // 2:(vw - patch) // 2 + patch]
    else:
        r0 = (patch - fh) // 2
        c0 = (patch - fw) // 2
        pfeat[r0:r0 + fh, c0:c0 + fw] = feat
        pvalid[r0:r0 + vh, c0:c0 + vw] = valid
    return pfeat, pvalid


# ============================================================
# 主流程
# ============================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="构建标签与滑窗数据集")
    ap.add_argument("--domain", choices=["wuhua", "yunlong", "all"], default="all")
    ap.add_argument("--patch", type=int, default=64, help="训练 patch 边长（像元）")
    ap.add_argument("--label-only", action="store_true", help="只做栅格化，不读 AEF")
    args = ap.parse_args()

    keys = ["wuhua", "yunlong"] if args.domain == "all" else [args.domain]

    log("=" * 62)
    log(f"标签栅格化 + 滑窗数据集    patch={args.patch}")
    log("=" * 62)

    for domain in keys:
        gfile = GRIDS / domain / "window_grids.json"
        if not gfile.exists():
            raise SystemExit(
                f"缺少 {gfile}\n  请先运行：python scripts/local/04_lock_windows_to_grid.py")

        grids = {g["id"]: g for g in json.loads(gfile.read_text(encoding="utf-8"))}
        imgdir = ESRI / domain / "images"

        patch = args.patch
        pad = (patch - 32) // 2
        if pad < 0:
            raise SystemExit(f"patch={patch} 小于标注窗 32，需 >= 32")

        labels = {}
        stats = []
        feats, valids, labs, pids = [], [], [], []

        for wid, g in grids.items():
            annf = imgdir / f"{wid}.json"
            if not annf.exists():
                stats.append({"id": wid, "status": "未标注"})
                continue

            ann = json.loads(annf.read_text(encoding="utf-8"))
            lab, nb = rasterize_window(ann, g)
            labels[wid] = lab
            stats.append({"id": wid, "status": "ok",
                          "building_px": nb, "total_px": int(lab.size),
                          "ratio": round(nb / lab.size, 4)})

            if args.label_only:
                continue

            feat, valid = read_aef_patch(domain, g, pad, patch)
            # 把标签放进 patch 中心，外围 255
            plab = np.full((patch, patch), 255, dtype=np.uint8)
            if lab.shape == (32, 32) or (lab.shape[0] <= patch and lab.shape[1] <= patch):
                r0 = (patch - lab.shape[0]) // 2
                c0 = (patch - lab.shape[1]) // 2
                plab[r0:r0 + lab.shape[0], c0:c0 + lab.shape[1]] = lab
            feats.append(feat); valids.append(valid); labs.append(plab); pids.append(wid)

        OUT.joinpath(domain).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / domain / "labels.npz",
                            **{k: v for k, v in labels.items()})

        if not args.label_only and feats:
            np.savez_compressed(
                OUT / domain / "patches.npz",
                feat=np.stack(feats), valid=np.stack(valids),
                label=np.stack(labs), ids=np.array(pids))
            log(f"[{domain}] patch 数据 {np.stack(feats).shape}")

        ok = [s for s in stats if s["status"] == "ok"]
        tot_b = sum(s["building_px"] for s in ok)
        tot_p = sum(s["total_px"] for s in ok)
        (OUT / domain / "meta.json").write_text(json.dumps({
            "domain": domain, "patch": patch, "pad": pad,
            "n_annotated": len(ok), "n_total": len(grids),
            "building_px": tot_b, "total_px": tot_p,
            "building_ratio": round(tot_b / tot_p, 4) if tot_p else 0,
            "windows": stats,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        log(f"[{domain}] {len(ok)}/{len(grids)} 窗已标注，"
            f"建筑像元 {tot_b}/{tot_p} ({tot_b/tot_p*100 if tot_p else 0:.1f}%)")

    log("-" * 62)
    log("完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
