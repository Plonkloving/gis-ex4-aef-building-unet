#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""云龙区制图对比：零样本 vs 5 窗微调

输入
    outputs/v12_aligned/map/yunlong_zero_prob.tif         零样本全区概率
    outputs/v12_aligned/map/yunlong_ft_n5_prob.tif        微调后全区概率
    data/boundary/yunlong_320303.geojson                  云龙区行政边界

做三件事
    1. 按行政边界裁剪，只统计区内像元
       整幅 AEF 瓦片是 8192×8192 = 8192 km² 的方形覆盖，
       远大于云龙区（约 118 km²）。不裁边直接统计会把区外
       建成区也算进来，占比严重虚高。
    2. 输出区内分级图、两版差异图
    3. 打印区内对比统计

产物
    outputs/v12_aligned/map/
        yunlong_area_compare.png     四联图：零样本/微调/差异/两版叠加
        yunlong_area_stats.json      区内统计

用法
    python map_yunlong_fewshot.py
    python map_yunlong_fewshot.py --threshold 0.5
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MAP_DIR = HERE / "outputs" / "v12_aligned" / "map"
ZERO_PROB = MAP_DIR / "yunlong_zero_prob.tif"
FT_PROB = MAP_DIR / "yunlong_ft_n5_test_prob.tif"
BOUNDARY = (HERE.parents[1] / "data" / "boundary"
            / "yunlong_320303.geojson")


def log(msg):
    print(msg, flush=True)


def load_prob(path):
    import rasterio
    if not path.is_file():
        raise SystemExit("找不到概率图：" + str(path))
    with rasterio.open(path) as ds:
        prob = ds.read(1)
        meta = {"crs": ds.crs, "transform": ds.transform,
                "width": ds.width, "height": ds.height}
    nodata = prob == -9999
    prob = np.where(nodata, np.nan, prob).astype(np.float32)
    meta["valid_frac"] = float((~nodata).mean())
    return prob, meta


def district_mask(meta, boundary_path):
    """
    把行政区多边形栅格化成与概率图同网格的布尔掩膜。

    用 geometry_mask(invert=True)：多边形覆盖处为 True。
    不做重投影——两者都是 EPSG:32650，若不匹配会直接报错而不是悄悄错位。
    """
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom

    if not boundary_path.is_file():
        raise SystemExit("找不到边界文件：" + str(boundary_path))

    data = json.loads(boundary_path.read_text(encoding="utf-8"))
    # 边界文件是 WGS84 经纬度（无 crs 字段，坐标在 117°E / 34°N 量级），
    # 栅格是 EPSG:32650。必须先投影，直接栅格化会得到全 False 的空掩膜。
    geoms = [transform_geom("EPSG:4326", str(meta["crs"]), f["geometry"])
             for f in data["features"]]

    mask = geometry_mask(geoms, out_shape=(meta["height"], meta["width"]),
                         transform=meta["transform"], invert=True)
    return mask


def stats(prob, mask, threshold):
    """区内指标：像元数、面积、建筑占比、概率分位。"""
    v = prob[mask]
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise SystemExit("区内没有有效像元，检查边界与栅格是否同网格")

    built = v >= threshold
    # AEF 10 m 分辨率，单像元 100 m² = 1e-4 km²
    return {
        "n_pixels": int(v.size),
        "area_km2": round(v.size * 1e-4, 2),
        "n_built": int(built.sum()),
        "built_frac": round(float(built.mean()), 4),
        "built_area_km2": round(float(built.sum()) * 1e-4, 2),
        "prob_quantiles": {
            str(q): round(float(np.quantile(v, q)), 4)
            for q in (0.5, 0.75, 0.9, 0.95, 0.99)
        },
        "prob_mean": round(float(v.mean()), 4),
    }


def make_figure(zero, ft, mask, threshold, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError:
        log("matplotlib 不可用，跳过对比图")
        return

    # 裁到区内包围盒，避免大图空白
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    r0, r1 = np.flatnonzero(rows)[[0, -1]]
    c0, c1 = np.flatnonzero(cols)[[0, -1]]
    pad = 8
    r0, c0 = max(0, r0 - pad), max(0, c0 - pad)
    r1, c1 = min(mask.shape[0], r1 + pad), min(mask.shape[1], c1 + pad)

    z = zero[r0:r1, c0:c1]
    f = ft[r0:r1, c0:c1]
    m = mask[r0:r1, c0:c1]

    zb = (z >= threshold) & m
    fb = (f >= threshold) & m

    fig, axes = plt.subplots(1, 4, figsize=(18, 5.6), dpi=120)

    im0 = axes[0].imshow(np.where(m, z, np.nan), cmap="viridis",
                         vmin=0, vmax=1)
    axes[0].set_title("Zero-shot probability", fontsize=10)
    fig.colorbar(im0, ax=axes[0], fraction=0.035)

    cmap2 = ListedColormap(["#f2f2f2", "#c0392b"])
    axes[1].imshow(np.where(m, fb.astype(float), np.nan), cmap=cmap2,
                   vmin=0, vmax=1)
    axes[1].set_title("Fine-tuned (5 windows)  built=%.2f%%"
                      % (fb.sum() / max(1, m.sum()) * 100), fontsize=10)

    # 差异：仅微调新增 / 仅零样本有 / 两者一致
    diff = np.zeros_like(z, dtype=float)
    diff[np.where(m, (fb & ~zb), False)] = 1.0     # 微调新增
    diff[np.where(m, (zb & ~fb), False)] = -1.0    # 微调丢失
    cmap3 = ListedColormap(["#7f8c8d", "#f39c12", "#2980b9"])
    im3 = axes[2].imshow(np.where(m, diff, np.nan), cmap=cmap3,
                         vmin=-1, vmax=1)
    axes[2].set_title("Change (blue=lost, orange=new)", fontsize=10)
    fig.colorbar(im3, ax=axes[2], fraction=0.035, ticks=[-1, 0, 1])

    axes[3].imshow(np.where(m, zb.astype(float), np.nan), cmap=cmap2,
                   vmin=0, vmax=1, alpha=0.45, label="zero-shot")
    axes[3].imshow(np.where(m, fb.astype(float), np.nan), cmap=cmap2,
                   vmin=0, vmax=1, alpha=0.45)
    axes[3].set_title("Overlay (both built = solid)", fontsize=10)

    for ax in axes:
        ax.axis("off")

    fig.suptitle("Yunlong district: zero-shot vs 5-window fine-tuned", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    log("对比图 " + str(out_png))


def main():
    ap = argparse.ArgumentParser(description="云龙区制图对比")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--zero", default=str(ZERO_PROB))
    ap.add_argument("--ft", default=str(FT_PROB))
    args = ap.parse_args()

    log("=" * 64)
    log("云龙区制图对比  阈值 %.2f" % args.threshold)
    log("=" * 64)

    z, meta = load_prob(Path(args.zero))
    f, meta_f = load_prob(Path(args.ft))
    if z.shape != f.shape:
        raise SystemExit("两张概率图尺寸不一致：%s vs %s" % (z.shape, f.shape))

    mask = district_mask(meta, BOUNDARY)
    log("栅格 %d x %d  区内像元 %d (%.2f km²)"
        % (meta["width"], meta["height"], int(mask.sum()),
           mask.sum() * 1e-4))

    sz = stats(z, mask, args.threshold)
    sf = stats(f, mask, args.threshold)

    log("-" * 64)
    log("  %-12s %10s %10s" % ("", "零样本", "微调5窗"))
    log("  %-12s %10.2f %10.2f" % ("区内面积 km²", sz["area_km2"],
                                   sf["area_km2"]))
    log("  %-12s %10.2f %10.2f" % ("建筑面积 km²", sz["built_area_km2"],
                                   sf["built_area_km2"]))
    log("  %-12s %9.2f%% %9.2f%%" % ("建筑占比",
                                     sz["built_frac"] * 100,
                                     sf["built_frac"] * 100))
    log("  %-12s %10.4f %10.4f" % ("概率均值", sz["prob_mean"],
                                   sf["prob_mean"]))
    log("  %-12s %10.4f %10.4f" % ("P90", sz["prob_quantiles"]["0.9"],
                                   sf["prob_quantiles"]["0.9"]))
    log("-" * 64)

    zb = (z >= args.threshold) & mask
    fb = (f >= args.threshold) & mask
    both = int((zb & fb).sum())
    only_z = int((zb & ~fb).sum())
    only_f = int((fb & ~zb).sum())
    log("区内一致性：两版均为建筑 %d  仅零样本 %d  仅微调 %d"
        % (both, only_z, only_f))
    if both + only_z + only_f:
        inter = both
        union = both + only_z + only_f
        log("区内两版 IoU %.4f" % (inter / union))
    log("-" * 64)

    out_json = MAP_DIR / "yunlong_area_stats.json"
    out_json.write_text(json.dumps({
        "threshold": args.threshold,
        "district": "yunlong_320303",
        "resolution_m": 10,
        "zero_shot": sz,
        "finetuned_5win": sf,
        "agreement": {"both_built": both, "only_zero": only_z,
                      "only_ft": only_f,
                      "iou_between_versions":
                          round(both / max(1, both + only_z + only_f), 4)},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log("统计 " + str(out_json))

    make_figure(z, f, mask, args.threshold,
                MAP_DIR / "yunlong_area_compare.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
