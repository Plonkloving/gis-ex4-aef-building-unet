#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""labelme 标注 → U-Net 标签栅格

把 labelme 的多边形（像素坐标）投影到 AEF 10 m 网格，输出 0/1 二值标签。

目录（均在本脚本所在目录下）
    Annotations/<domain>/*.json       标注源
    Annotations/<domain>/*.png        对应影像
    grid/<domain>_window_grids.json   AEF 网格定义
    unet_labels/<domain>/             输出

输出
    <wid>_label.png   取值 0=非建筑，1=建筑
    _summary.csv      每窗统计
    _manifest.json    网格定义与参数
    _preview.png      影像/标签对照

用法
    python convert_labels_to_unet.py
    python convert_labels_to_unet.py --domain wuhua --format png --min-ratio 0.3
"""

import argparse
import csv
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))

# 两个域的固定路径（字面拼接，运行期不变）
PATHS = {
    "wuhua": {
        "anno": os.path.join(ROOT, "Annotations", "wuhua"),
        "grid": os.path.join(ROOT, "grid", "wuhua_window_grids.json"),
        "out": os.path.join(ROOT, "unet_labels", "wuhua"),
    },
    "yunlong": {
        "anno": os.path.join(ROOT, "Annotations", "yunlong"),
        "grid": os.path.join(ROOT, "grid", "yunlong_window_grids.json"),
        "out": os.path.join(ROOT, "unet_labels", "yunlong"),
    },
}

WUHUA_WIDS = (
    "wuhua_w01", "wuhua_w02", "wuhua_w03", "wuhua_w04", "wuhua_w05", "wuhua_w06",
    "wuhua_w07", "wuhua_w08", "wuhua_w09", "wuhua_w10", "wuhua_w11", "wuhua_w12",
    "wuhua_w13", "wuhua_w14", "wuhua_w15", "wuhua_w16", "wuhua_w17", "wuhua_w18",
    "wuhua_w19", "wuhua_w20", "wuhua_w21", "wuhua_w22", "wuhua_w23", "wuhua_w24",
    "wuhua_w25", "wuhua_w26", "wuhua_w27", "wuhua_w28", "wuhua_w29", "wuhua_w30",
    "wuhua_w31", "wuhua_w32", "wuhua_w33", "wuhua_w34", "wuhua_w35", "wuhua_w36",
    "wuhua_w37", "wuhua_w38", "wuhua_w39", "wuhua_w40", "wuhua_w41", "wuhua_w42",
    "wuhua_w43", "wuhua_w44", "wuhua_w45", "wuhua_w46", "wuhua_w47", "wuhua_w48",
)

YUNLONG_WIDS = (
    "yunlong_w01", "yunlong_w02", "yunlong_w03", "yunlong_w04", "yunlong_w05",
    "yunlong_w06", "yunlong_w07", "yunlong_w08", "yunlong_w09", "yunlong_w10",
    "yunlong_w11", "yunlong_w12", "yunlong_w13", "yunlong_w14", "yunlong_w15",
    "yunlong_w16", "yunlong_w17", "yunlong_w18", "yunlong_w19", "yunlong_w20",
    "yunlong_w21", "yunlong_w22", "yunlong_w23", "yunlong_w24",
)

BUILDING_LABELS = ("building", "buildings")
POLYGON_TYPES = (None, "polygon", "rectangle", "rotation")


def log(msg):
    print(msg, flush=True)


def safe_out(out_dir, filename):
    """
    在输出目录下生成文件路径，并确认归一化后仍位于该目录内。

    两道校验：
      1. 文件名本身不得含路径分隔符或以上级目录片段开头
      2. realpath 之后，其父目录必须恰好等于输出目录的 realpath

    窗口 ID 来自常量表、文件名是 wid + 固定后缀，理论上不含分隔符；
    这里统一过一道校验，防止未来改常量表时误引入路径片段，
    或输出目录被符号链接指向别处导致越界写入。
    """
    name = str(filename)
    if os.sep in name or (os.altsep and os.altsep in name) or name.startswith(".."):
        raise SystemExit("文件名含路径片段：" + name)
    root = os.path.realpath(out_dir)
    joined = os.path.join(os.path.realpath(out_dir), os.path.basename(name))
    p = os.path.realpath(joined)
    if os.path.dirname(p) != root:
        raise SystemExit("拒绝写入输出目录之外：" + p)
    return p


def point_in_polygon(poly, x, y):
    """射线法：点 (x,y) 是否在多边形内。"""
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


def rasterize(shapes, grid, min_ratio=0.3, samples=3):
    """
    多边形 → 10 m 像元标签。

    每个像元取 3×3 个采样点，落在多边形内的比例 ≥ min_ratio 记为 1。
    min_ratio 默认 0.3：人工描绘的屋顶边界通常略小于真实屋顶，
    用 0.5 会系统性低估小建筑。
    """
    ncol, nrow = grid["grid_shape"]
    ix0, iy0, ix1, iy1 = grid["grid_in_image_px"]

    sx = (ix1 - ix0) / float(ncol) if ncol else 1.0
    sy = (iy1 - iy0) / float(nrow) if nrow else 1.0

    cover = np.zeros((nrow, ncol), dtype=np.float32)
    offs = np.linspace(0.5 / samples, 1.0 - 0.5 / samples, samples)

    for s in shapes:
        if s.get("label") not in BUILDING_LABELS:
            continue
        if s.get("shape_type") not in POLYGON_TYPES:
            continue
        pts = s.get("points") or []
        if len(pts) < 3:
            continue

        # 影像像素坐标 → 像元坐标
        poly = np.array([[(p[0] - ix0) / sx, (p[1] - iy0) / sy] for p in pts],
                        dtype=np.float64)

        c0 = max(0, int(math.floor(poly[:, 0].min())))
        c1 = min(ncol, int(math.ceil(poly[:, 0].max())) + 1)
        r0 = max(0, int(math.floor(poly[:, 1].min())))
        r1 = min(nrow, int(math.ceil(poly[:, 1].max())) + 1)
        if c1 <= c0 or r1 <= r0:
            continue

        for r in range(r0, r1):
            for c in range(c0, c1):
                hit = 0
                for dy in offs:
                    for dx in offs:
                        if point_in_polygon(poly, c + dx, r + dy):
                            hit += 1
                if hit:
                    frac = hit / float(samples * samples)
                    if frac > cover[r, c]:
                        cover[r, c] = frac

    label = np.zeros((nrow, ncol), dtype=np.uint8)
    label[cover >= min_ratio] = 1
    return label


def run(domain, wids, fmt, min_ratio, preview):
    p = PATHS[domain]
    if not os.path.isdir(p["anno"]):
        log("[" + domain + "] 无标注目录，跳过")
        return
    if not os.path.isfile(p["grid"]):
        log("[" + domain + "] 缺少网格定义，跳过")
        return

    with open(p["grid"], "r", encoding="utf-8") as f:
        grids = {g["id"]: g for g in json.load(f)}

    if not os.path.isdir(p["out"]):
        os.makedirs(p["out"])

    log("[" + domain + "] 清单 " + str(len(wids))
        + " 窗，网格 " + str(len(grids)) + " 条")

    recs = []
    missing = []

    for wid in wids:
        g = grids.get(wid)
        if g is None:
            missing.append(wid)
            continue

        src = os.path.join(p["anno"], wid + ".json")
        if not os.path.isfile(src):
            continue

        with open(src, "r", encoding="utf-8") as f:
            data = json.load(f)

        shapes = data.get("shapes", [])
        label = rasterize(shapes, g, min_ratio=min_ratio)

        name = wid + "_label." + fmt
        dst = safe_out(p["out"], name)
        if fmt == "png":
            Image.fromarray(label, mode="L").save(dst)
        else:
            np.save(dst, label)

        nb = int((label == 1).sum())
        tot = int(label.size)
        recs.append({
            "id": wid,
            "label_file": name,
            "cols": int(label.shape[1]),
            "rows": int(label.shape[0]),
            "n_shapes": len(shapes),
            "building_px": nb,
            "total_px": tot,
            "ratio": round(nb / float(tot), 4) if tot else 0.0,
            "empty": nb == 0,
            "crs": g["crs"],
            "transform": g["grid_transform"],
        })
        log("  " + wid + "  " + str(label.shape[1]) + "x" + str(label.shape[0])
            + "  建筑 " + str(nb) + " px")

    if missing:
        log("  [警告] " + str(len(missing)) + " 窗无网格：" + str(missing[:5]))

    rows_csv = [["id", "label_file", "cols", "rows", "n_shapes",
                 "building_px", "total_px", "ratio", "empty"]]
    for r in recs:
        rows_csv.append([r["id"], r["label_file"], r["cols"], r["rows"],
                         r["n_shapes"], r["building_px"], r["total_px"],
                         r["ratio"], int(r["empty"])])
    buf = io.StringIO()
    csv.writer(buf).writerows(rows_csv)
    safe_out(p["out"], "_summary.csv").write_text(buf.getvalue(),
                                                  encoding="utf-8-sig")

    man = {
        "domain": domain,
        "format": fmt,
        "min_ratio": min_ratio,
        "class_map": {"0": "non-building", "1": "building"},
        "n_converted": len(recs),
        "n_empty": sum(1 for r in recs if r["empty"]),
        "windows": recs,
    }
    safe_out(p["out"], "_manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    if preview:
        preview_image(p["anno"], p["out"], domain, recs, fmt)

    nb = sum(r["building_px"] for r in recs)
    nt = sum(r["total_px"] for r in recs)
    ratio = (nb / float(nt) * 100) if nt else 0.0
    log("[" + domain + "] 完成 " + str(len(recs)) + " 窗，建筑像元 "
        + str(nb) + "/" + str(nt) + " (" + format(ratio, ".2f") + "%)，空窗 "
        + str(sum(1 for r in recs if r["empty"])))


def preview_image(anno_dir, out_dir, domain, recs, fmt, n=6):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    picked = sorted([r for r in recs if not r["empty"]],
                    key=lambda r: abs(r["ratio"] - 0.15))[:n]
    if not picked:
        return

    fig, axes = plt.subplots(2, len(picked),
                             figsize=(3.2 * len(picked), 6.8), dpi=110)
    if len(picked) == 1:
        axes = axes.reshape(2, 1)

    for i, r in enumerate(picked):
        wid = r["id"]
        img = Image.open(os.path.join(anno_dir, wid + ".png")).convert("RGB")
        lab_path = safe_out(out_dir, r["label_file"])
        lab = (np.array(Image.open(lab_path)) if fmt == "png"
               else np.load(lab_path))

        axes[0, i].imshow(img)
        axes[0, i].set_title(wid, fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].imshow(lab, cmap="gray", vmin=0, vmax=1,
                          interpolation="nearest")
        axes[1, i].set_title(str(r["building_px"]) + " px", fontsize=9)
        axes[1, i].axis("off")

    fig.suptitle(domain + ": imagery (top) vs label (bottom)", fontsize=11)
    fig.tight_layout()
    fig.savefig(safe_out(out_dir, "_preview.png"))
    plt.close(fig)
    log("  预览图 _preview.png")


def main():
    ap = argparse.ArgumentParser(description="labelme 标注 → U-Net 标签栅格")
    ap.add_argument("--domain", default="all",
                    choices=["wuhua", "yunlong", "all"])
    ap.add_argument("--format", default="png", choices=["png", "npy"])
    ap.add_argument("--min-ratio", type=float, default=0.3)
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    log("=" * 64)
    log("labelme -> U-Net 标签转换   格式=" + args.format
        + "  阈值=" + str(args.min_ratio))
    log("根目录 " + ROOT)
    log("=" * 64)

    pv = not args.no_preview

    if args.domain in ("wuhua", "all"):
        run("wuhua", WUHUA_WIDS, args.format, args.min_ratio, pv)

    if args.domain in ("yunlong", "all"):
        run("yunlong", YUNLONG_WIDS, args.format, args.min_ratio, pv)

    log("-" * 64)
    log("输出 unet_labels/<domain>/")
    log("U-Net 读取：arr = np.array(Image.open('wuhua_w19_label.png'))")
    return 0


if __name__ == "__main__":
    sys.exit(main())