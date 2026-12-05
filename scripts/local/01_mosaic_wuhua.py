#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""拼接五华区 AEF 两景瓦片（零重采样、零错位）

为什么能做到完美接缝
    两景瓦片的网格关系是严格对齐的：
      · 东西向原点相同（x = 254240.0），宽度相同（8192 像元）
      · 像元大小相同（10 m），CRS 相同（EPSG:32648）
      · 北景南界 y = 2785280.0 与南景北界 y = 2785280.0 完全相等
    因此拼接就是「上下直接堆叠」，不涉及任何重采样、插值或半像元偏移。
    唯一需要确认的是 VRT 的翻正是否为纯行翻转，本脚本会逐像元验证。

产物
    aef_2024_wuhua_mosaic.tif   int8 / 8192 x 16384 / 64 波段 / EPSG:32648
                                原始编码值（-128 为 NoData），未解码
                                供后续裁剪、解码、多次实验复用

用法
    python scripts/local/01_mosaic_wuhua.py
    python scripts/local/01_mosaic_wuhua.py --preview   # 额外输出接缝预览图
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"

NORTH_VRT = DATA / "aef/2024/48N/xx2i3ze8n09zwpccd-0000000000-0000008192.vrt"
SOUTH_VRT = DATA / "aef/2024/48N/xyjszsc0q6dm59qst-0000008192-0000008192.vrt"
NORTH_TIF = DATA / "aef/2024/48N/xx2i3ze8n09zwpccd-0000000000-0000008192.tiff"
SOUTH_TIF = DATA / "aef/2024/48N/xyjszsc0q6dm59qst-0000008192-0000008192.tiff"

OUT_TIF = DATA / "aef/2024/48N/aef_2024_wuhua_mosaic.tif"
OUT_LOG = DATA / "aef/2024/48N/aef_2024_wuhua_mosaic_log.json"
OUT_PREVIEW = DATA / "aef/2024/48N/wuhua_seam_preview.png"

NODATA = -128
STRIP = 512          # 每次读取/写入的行数，控制内存


def log(msg: str) -> None:
    import time
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check_grid(north, south) -> dict:
    """校验两景网格严格对齐，返回拼接参数。任何一项不满足即中止。"""
    nt, st = north.transform, south.transform

    ok = True

    def req(cond, msg):
        nonlocal ok
        if not cond:
            log(f"  [不通过] {msg}")
            ok = False
        return cond

    log("网格对齐校验")
    req(north.crs == south.crs, f"CRS 不一致：{north.crs} / {south.crs}")
    req(north.width == south.width, f"宽度不一致：{north.width} / {south.width}")
    req(abs(nt.a - st.a) < 1e-9, f"像元 X 步长不一致：{nt.a} / {st.a}")
    req(abs(nt.e - st.e) < 1e-9, f"像元 Y 步长不一致：{nt.e} / {st.e}")
    req(abs(nt.c - st.c) < 1e-9, f"原点 X 不一致：{nt.c} / {st.c}")

    # 北景南界必须等于南景北界
    north_south_edge = nt.f + nt.e * north.height
    south_north_edge = st.f
    gap = north_south_edge - south_north_edge
    req(abs(gap) < 1e-6,
        f"南北界不吻合：北景南界 {north_south_edge} vs 南景北界 {south_north_edge}，差 {gap} m")

    log(f"  CRS {north.crs}  像元 {nt.a} x {abs(nt.e)}")
    log(f"  原点 X {nt.c}  宽度 {north.width}")
    log(f"  北景 y {north_south_edge:.1f} .. {nt.f:.1f}")
    log(f"  南景 y {south_north_edge:.1f} .. {st.f + st.e * south.height:.1f}")
    log(f"  接缝 y = {south_north_edge:.1f}，上下界差 {gap:.9f} m")
    log(f"  结论：{'网格严格对齐，可零重采样堆叠' if ok else '不满足零重采样条件'}")

    if not ok:
        raise SystemExit("网格不对齐，拒绝拼接，请检查瓦片来源与 VRT")

    return {
        "crs": str(north.crs),
        "res": [nt.a, nt.e],
        "tile_width": north.width,
        "tile_height": north.height,
        "origin_x": nt.c,
        "north_top_y": nt.f,
        "seam_y": south_north_edge,
        "south_bottom_y": st.f + st.e * south.height,
        "mosaic_width": north.width,
        "mosaic_height": north.height * 2,
        "gap_m": gap,
    }


def verify_vrt_is_pure_flip(vrt_path: Path, tif_path: Path) -> bool:
    """
    验证 VRT 相对原始 TIFF 是否为纯行翻转（无插值、无行列偏移）。

    方法：VRT 第 0 行应与 TIFF 最后一行逐像元相等；
          第 0 列应与 TIFF 第 0 列逐像元相等（确认无横向位移）。
    同时检查中间抽样的若干行/列。
    """
    with rasterio.open(vrt_path) as v, rasterio.open(tif_path) as t:
        h, w = v.height, v.width
        # 行翻转：VRT 第 r 行 == TIFF 第 (h-1-r) 行
        for r in (0, 1, 137, h // 2, h - 2, h - 1):
            a = v.read(1, window=Window(0, r, w, 1))
            b = t.read(1, window=Window(0, h - 1 - r, w, 1))
            if not np.array_equal(a, b):
                log(f"  [失败] 第 {r} 行与 TIFF 第 {h-1-r} 行不一致")
                return False
        # 列对齐：VRT 第 c 列 == TIFF 第 c 列（在翻转后的行上）
        for c in (0, 1, 5000, w - 1):
            a = v.read(1, window=Window(c, h // 2, 1, 1))
            b = t.read(1, window=Window(c, h - 1 - h // 2, 1, 1))
            if not np.array_equal(a, b):
                log(f"  [失败] 第 {c} 列存在横向偏移")
                return False
    return True


def build_mosaic(north, south, out_path: Path, strip: int) -> dict:
    """按行堆叠写出拼接结果。北景在上，南景在下。"""
    W = north.width
    H_n = north.height
    H_s = south.height
    H = H_n + H_s
    bands = north.count

    profile = {
        "driver": "GTiff",
        "width": W,
        "height": H,
        "count": bands,
        "dtype": "int8",
        "crs": north.crs,
        "transform": rasterio.transform.Affine(
            north.transform.a, 0.0, north.transform.c,
            0.0, north.transform.e, north.transform.f),
        "nodata": NODATA,
        "compress": "zstd",
        "zstd_level": 6,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "BIGTIFF": "IF_SAFER",
        "interleave": "pixel",
    }
    for i, desc in enumerate(north.descriptions, start=1):
        pass  # 描述在写入后统一设置

    out_path.parent.mkdir(parents=True, exist_ok=True)
    valid_cnt = {"north": 0, "south": 0}
    px_cnt = 0

    with rasterio.open(out_path, "w", **profile) as dst:
        # 北景：写到 0 .. H_n
        log(f"  写入北景 rows 0 .. {H_n}")
        for r0 in range(0, H_n, strip):
            r1 = min(r0 + strip, H_n)
            arr = north.read(window=Window(0, r0, W, r1 - r0))
            dst.write(arr, window=Window(0, r0, W, r1 - r0))
            valid_cnt["north"] += int((~(arr == NODATA).any(axis=0)).sum())
            px_cnt += (r1 - r0) * W

        # 南景：写到 H_n .. H_n+H_s
        log(f"  写入南景 rows {H_n} .. {H}")
        for r0 in range(0, H_s, strip):
            r1 = min(r0 + strip, H_s)
            arr = south.read(window=Window(0, r0, W, r1 - r0))
            dst.write(arr, window=Window(0, H_n + r0, W, r1 - r0))
            valid_cnt["south"] += int((~(arr == NODATA).any(axis=0)).sum())

        # 波段描述沿用（A00..A63）
        for i, desc in enumerate(north.descriptions, start=1):
            dst.set_band_description(i, desc)

    return {
        "bands": bands,
        "width": W,
        "height": H,
        "north_rows": [0, H_n],
        "south_rows": [H_n, H],
        "valid_pixels_north": valid_cnt["north"],
        "valid_pixels_south": valid_cnt["south"],
        "total_pixels": px_cnt + H_s * W,
    }


def verify_seam(out_path: Path, north, south) -> dict:
    """接缝前后逐像元核验：拼接图北景末行 == 北景 VRT 末行，南景首行 == 南景 VRT 首行。"""
    with rasterio.open(out_path) as m:
        H_n = north.height
        W = north.width
        seam = H_n

        a = m.read(window=Window(0, seam - 1, W, 1))     # 拼接图接缝上一行
        b = north.read(window=Window(0, H_n - 1, W, 1))  # 北景末行
        c = m.read(window=Window(0, seam, W, 1))         # 拼接图接缝下一行
        d = south.read(window=Window(0, 0, W, 1))        # 南景首行

        ok_n = np.array_equal(a, b)
        ok_s = np.array_equal(c, d)

        # 接缝两侧都不应是整行 NoData（否则说明有空隙）
        row_above_valid = int((~(a == NODATA).any(axis=0)).sum())
        row_below_valid = int((~(c == NODATA).any(axis=0)).sum())

        log(f"  接缝第 {seam-1} 行（北）有效 {row_above_valid}/{W}")
        log(f"  接缝第 {seam} 行（南）有效 {row_below_valid}/{W}")
        log(f"  北景末行逐像元一致：{ok_n}")
        log(f"  南景首行逐像元一致：{ok_s}")

        return {
            "seam_row": seam,
            "north_last_row_matches": bool(ok_n),
            "south_first_row_matches": bool(ok_s),
            "seam_row_above_valid": row_above_valid,
            "seam_row_below_valid": row_below_valid,
            "pass": bool(ok_n and ok_s),
        }


def spot_check(out_path: Path, north, south, n: int = 12) -> dict:
    """在拼接图随机取点，与对应源 VRT 逐像元比对全部 64 波段。"""
    rng = np.random.default_rng(42)
    with rasterio.open(out_path) as m:
        W, H = m.width, m.height
        H_n = north.height
        max_err = 0
        checked = 0
        details = []
        for _ in range(n):
            r = int(rng.integers(0, H))
            c = int(rng.integers(0, W))
            got = m.read(window=Window(c, r, 1, 1))[:, 0, 0]
            if r < H_n:
                ref = north.read(window=Window(c, r, 1, 1))[:, 0, 0]
                src = "north"
            else:
                ref = south.read(window=Window(c, r - H_n, 1, 1))[:, 0, 0]
                src = "south"
            err = int(np.abs(got.astype(int) - ref.astype(int)).max())
            max_err = max(max_err, err)
            checked += 1
            details.append({"row": r, "col": c, "source": src, "max_abs_err": err})
    log(f"  随机抽检 {checked} 点 × 64 波段，最大绝对误差 {max_err}")
    return {"points": checked, "max_abs_err": max_err, "details": details,
            "pass": max_err == 0}


def make_preview(out_path: Path, bands=(0, 1, 2), half=600) -> dict:
    """生成接缝处的伪彩预览，用于目视检查是否有错位。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("  matplotlib 不可用，跳过预览图")
        return {"skipped": True}

    with rasterio.open(out_path) as m:
        H_n = m.height // 2
        W = m.width
        r0 = max(0, H_n - half)
        r1 = min(m.height, H_n + half)
        c0 = max(0, W // 2 - half)
        c1 = min(W, W // 2 + half)
        arr = m.read([bands[0] + 1, bands[1] + 1, bands[2] + 1],
                     window=Window(c0, r0, c1 - c0, r1 - r0))

    img = np.moveaxis(arr, 0, -1).astype("float32")
    # 稳健拉伸，避免极端值压暗
    for k in range(img.shape[2]):
        lo, hi = np.percentile(img[..., k], [2, 98])
        img[..., k] = (img[..., k] - lo) / max(hi - lo, 1e-6)
    img = np.clip(img, 0, 1)

    seam_line = H_n - r0
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    ax.imshow(img)
    ax.axhline(seam_line, color="red", lw=0.8, ls="--", label="seam")
    ax.set_title("Wuhua AEF mosaic - seam preview (bands A00/A01/A02)")
    ax.set_xlabel(f"col in mosaic (from {c0})")
    ax.set_ylabel(f"row in mosaic (from {r0})")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_PREVIEW)
    plt.close(fig)
    log(f"  预览图已保存：{OUT_PREVIEW.name}")
    return {"preview": str(OUT_PREVIEW)}


def main() -> int:
    ap = argparse.ArgumentParser(description="拼接五华区 AEF 两景")
    ap.add_argument("--strip", type=int, default=STRIP)
    ap.add_argument("--preview", action="store_true", help="输出接缝预览图")
    args = ap.parse_args()

    log("=" * 60)
    log("五华区 AEF 两景拼接")
    log("=" * 60)

    for p in (NORTH_VRT, SOUTH_VRT):
        if not p.exists():
            raise SystemExit(f"[缺失] {p}")

    with rasterio.open(NORTH_VRT) as north, rasterio.open(SOUTH_VRT) as south:
        grid = check_grid(north, south)

        log("验证 VRT 翻正为纯行翻转（无插值、无横向偏移）")
        ok_n = verify_vrt_is_pure_flip(NORTH_VRT, NORTH_TIF)
        ok_s = verify_vrt_is_pure_flip(SOUTH_VRT, SOUTH_TIF)
        log(f"  北景：{'纯翻转，逐像元无损' if ok_n else '存在插值或偏移'}")
        log(f"  南景：{'纯翻转，逐像元无损' if ok_s else '存在插值或偏移'}")
        if not (ok_n and ok_s):
            raise SystemExit("VRT 非纯翻转，拼接会产生位移，已中止")

        log(f"拼接输出：{OUT_TIF.name}  {grid['mosaic_width']} x {grid['mosaic_height']}")
        log(f"  预计未压缩体积 {grid['mosaic_width']*grid['mosaic_height']*64/1e9:.2f} GB")
        info = build_mosaic(north, south, OUT_TIF, args.strip)

        log("接缝核验")
        seam = verify_seam(OUT_TIF, north, south)

        log("随机抽检（与源 VRT 逐像元比对）")
        spot = spot_check(OUT_TIF, north, south)

        prev = {}
        if args.preview:
            log("生成接缝预览图")
            prev = make_preview(OUT_TIF)

    report = {
        "output": str(OUT_TIF),
        "size_bytes": OUT_TIF.stat().st_size,
        "grid": grid,
        "mosaic": info,
        "vrt_pure_flip": {"north": ok_n, "south": ok_s},
        "seam_check": seam,
        "spot_check": spot,
        "preview": prev,
        "passed": bool(seam["pass"] and spot["pass"]),
    }
    OUT_LOG.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    log("-" * 60)
    log(f"输出 {OUT_TIF.name}  {OUT_TIF.stat().st_size/1e9:.2f} GB")
    log(f"接缝：{'通过' if seam['pass'] else '不通过'}")
    log(f"抽检：{'通过' if spot['pass'] else '不通过'}")
    log(f"日志：{OUT_LOG.name}")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
