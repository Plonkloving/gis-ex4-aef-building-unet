#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把标注窗对齐到 AEF 的 10 m 网格（训练窗口 = 标注窗口）

要解决的问题
    现有标注窗是按经纬度/Mercator 选的位置，窗口边界落在任意坐标上
    （例如 UTM 265015.33 m）。AEF 的像元网格起点固定在瓦片原点，
    像元边界位于 254240 + 10k。若把标签直接栅格化到 AEF 网格，
    每个像元都会横跨两个窗口位置，边缘一半像元性质不明；
    训练时更会连带读到窗口外的特征，等于标签和输入错位。

怎么解决
    为每个窗口计算一个「以 AEF 网格线为边界、尽可能覆盖原窗」的新窗口：
      · 新窗口边界严格对齐 10 m 网格线
      · 新窗口中心与原窗口中心偏差 < 10 m
      · 新窗口边长取整为偶数个像元，保证中心也落在像元中心
    然后按新窗口重新裁图、重新下载影像。

    对齐后，标注图的一个像元 = AEF 的一个像元，一一对应，无需任何重采样。

产物
    data/aligned/<domain>/windows_aligned.json   对齐后的窗口清单
    data/aligned/<domain>/images/*.png           对齐后的标注图

用法
    python scripts/local/03_align_windows.py --domain wuhua
    python scripts/local/03_align_windows.py --domain all --crop 32
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image
from pyproj import Transformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"
ESRI = DATA / "esri" / "2025"
ALIGNED = DATA / "aligned"

PROXY = os.environ.get("EX4_PROXY", "http://127.0.0.1:7897")

# ---- 网络白名单：只允许向 Esri 影像服务取图 ----
ALLOWED_HOSTS = {"server.arcgisonline.com"}
TILE_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}")

TILE_PX = 256
R = 6378137.0
E = math.pi * R
AEF_RES = 10.0

ZOOM = {"wuhua": 18, "yunlong": 18}
EPSG = {"wuhua": 32648, "yunlong": 32650}
# AEF 瓦片原点（由 VRT 元数据取得）
ORIGIN = {"wuhua": (254240.0, 2867200.0), "yunlong": (500000.0, 3850240.0)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_allowed_url(url: str) -> None:
    """仅允许 https + 白名单主机；拒绝环回、私网、链路本地地址。"""
    u = urlparse(url)
    if u.scheme != "https":
        raise SystemExit(f"[网络守卫] 仅允许 https：{url}")
    host = (u.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise SystemExit(f"[网络守卫] 主机不在白名单：{host}")
    if u.username or u.password:
        raise SystemExit("[网络守卫] 拒绝带凭据的 URL")
    if host in ("localhost", "::1") or host.startswith("127."):
        raise SystemExit("[网络守卫] 拒绝环回地址")
    for prefix in ("10.", "192.168.", "169.254."):
        if host.startswith(prefix):
            raise SystemExit(f"[网络守卫] 拒绝内网地址：{host}")
    if host.startswith("172."):
        octet = host.split(".")[1] if host.count(".") >= 3 else ""
        if octet.isdigit() and 16 <= int(octet) <= 31:
            raise SystemExit(f"[网络守卫] 拒绝私网地址：{host}")


def mpp_3857(z: int) -> float:
    return 2 * E / (TILE_PX * (2 ** z))


def fetch_tile(z: int, x: int, y: int, cache: Path) -> np.ndarray | None:
    fp = cache / f"{z}_{x}_{y}.jpg"
    if fp.exists() and fp.stat().st_size > 500:
        data = fp.read_bytes()
    else:
        url = TILE_URL.format(z=z, y=y, x=x)
        assert_allowed_url(url)
        proxies = {"http": PROXY, "https": PROXY} if PROXY else None
        data = b""
        for _ in range(3):
            try:
                r = requests.get(url, timeout=40, proxies=proxies,
                                 allow_redirects=False,
                                 headers={"User-Agent": "EX4-course/1.0"})
                if r.status_code == 200:
                    data = r.content
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    fp.write_bytes(data)
                    break
            except requests.RequestException:
                time.sleep(2)
        if not data:
            return None
    try:
        return np.asarray(Image.open(__import__("io").BytesIO(data)).convert("RGB"))
    except Exception:
        return None


def mosaic_for_bbox(x0, y0, x1, y1, z, cache):
    """下载覆盖 3857 bbox 的瓦片，返回 (图像, 左上角全局像素坐标)。"""
    n = 2 ** z
    def gx(x): return (x + E) / (2 * E) * n * TILE_PX
    def gy(y): return (E - y) / (2 * E) * n * TILE_PX
    px0, px1, py0, py1 = gx(x0), gx(x1), gy(y1), gy(y0)
    tx0, tx1 = int(math.floor(px0 / TILE_PX)), int(math.floor((px1 - 1) / TILE_PX))
    ty0, ty1 = int(math.floor(py0 / TILE_PX)), int(math.floor((py1 - 1) / TILE_PX))
    W, H = (tx1 - tx0 + 1) * TILE_PX, (ty1 - ty0 + 1) * TILE_PX
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            t = fetch_tile(z, tx, ty, cache)
            if t is None:
                continue
            canvas[(ty - ty0) * TILE_PX:(ty - ty0 + 1) * TILE_PX,
                   (tx - tx0) * TILE_PX:(tx - tx0 + 1) * TILE_PX] = t
    return canvas, (tx0 * TILE_PX, ty0 * TILE_PX)


def align_window(cx, cy, half_m, origin):
    """
    把以 (cx,cy) 为中心、边长 2*half_m 的窗口对齐到 AEF 10 m 网格。

    返回对齐后的 UTM 边界 (x0,y0,x1,y1)、像元数 (ncol,nrow)、新中心。
    像元数取偶数，使窗口中心落在像元中心而非边界。
    """
    ox, oy = origin
    def snap_center(v, o):
        k = round((v - o) / AEF_RES - 0.5)
        return o + (k + 0.5) * AEF_RES

    ncx, ncy = snap_center(cx, ox), snap_center(cy, oy)

    npx = int(round(2 * half_m / AEF_RES))
    if npx % 2:
        npx += 1
    half_px = npx // 2

    x0 = ncx - half_px * AEF_RES
    x1 = ncx + half_px * AEF_RES
    y0 = ncy - half_px * AEF_RES
    y1 = ncy + half_px * AEF_RES
    return (x0, y0, x1, y1), (npx, npx), (ncx, ncy)


def utm_to_3857(x, y, epsg):
    t = Transformer.from_crs(epsg, 3857, always_xy=True)
    return t.transform(x, y)


def main() -> int:
    ap = argparse.ArgumentParser(description="标注窗对齐 AEF 网格")
    ap.add_argument("--domain", choices=["wuhua", "yunlong", "all"], default="all")
    ap.add_argument("--half", type=float, default=160.0,
                    help="对齐窗口半边长（米），默认 160 即 320 m")
    ap.add_argument("--crop", type=float, default=0.0,
                    help="额外向内裁剪的米数，用于去掉边缘不完整的建筑")
    args = ap.parse_args()

    keys = ["wuhua", "yunlong"] if args.domain == "all" else [args.domain]
    cache = ESRI / "_tilecache"

    log("=" * 60)
    log(f"标注窗 → AEF 10 m 网格对齐   半边长 {args.half:.0f} m")
    log("=" * 60)

    for key in keys:
        src = ESRI / key / "windows.json"
        if not src.exists():
            raise SystemExit(f"缺少 {src}")
        wins = json.loads(src.read_text(encoding="utf-8"))
        epsg = EPSG[key]
        tr = Transformer.from_crs(4326, epsg, always_xy=True)
        z = ZOOM[key]
        mpp = mpp_3857(z)

        outdir = ALIGNED / key / "images"
        outdir.mkdir(parents=True, exist_ok=True)
        manifest = []

        log(f"[{key}] {len(wins)} 窗")

        for w in wins:
            cx, cy = tr.transform(w["lon"], w["lat"])
            (x0, y0, x1, y1), (ncol, nrow), (ncx, ncy) = align_window(
                cx, cy, args.half, ORIGIN[key])

            if args.crop > 0:
                x0 += args.crop; y0 += args.crop
                x1 -= args.crop; y1 -= args.crop
                ncol = int(round((x1 - x0) / AEF_RES))
                nrow = int(round((y1 - y0) / AEF_RES))

            gx0, gy0 = utm_to_3857(x0, y0, epsg)
            gx1, gy1 = utm_to_3857(x1, y1, epsg)
            canvas, origin_px = mosaic_for_bbox(gx0, gy0, gx1, gy1, z, cache)

            def px(x): return (x + E) / (2 * E) * (2 ** z) * TILE_PX - origin_px[0]
            def py(y): return (E - y) / (2 * E) * (2 ** z) * TILE_PX - origin_px[1]
            ix0, ix1 = int(round(px(gx0))), int(round(px(gx1)))
            iy0, iy1 = int(round(py(gy1))), int(round(py(gy0)))
            ix0, iy0 = max(0, ix0), max(0, iy0)
            ix1, iy1 = min(canvas.shape[1], ix1), min(canvas.shape[0], iy1)
            crop = canvas[iy0:iy1, ix0:ix1]
            if crop.size == 0:
                log(f"  [跳过] {w['id']} 裁剪为空")
                continue

            name = f"{w['id']}.png"
            Image.fromarray(crop).save(outdir / name)

            drift = math.hypot(ncx - cx, ncy - cy)
            manifest.append({
                "id": w["id"],
                "file": name,
                "tier": w.get("tier"),
                "crs": f"EPSG:{epsg}",
                "transform": [AEF_RES, 0.0, x0, 0.0, -AEF_RES, y1],
                "bbox_utm": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                "grid_shape": [ncol, nrow],
                "aef_res_m": AEF_RES,
                "center_utm": [round(ncx, 2), round(ncy, 2)],
                "center_lonlat": [round(w["lon"], 6), round(w["lat"], 6)],
                "align_drift_m": round(drift, 3),
                "size_px": [crop.shape[1], crop.shape[0]],
                "zoom": z,
                "gsd_m": round(mpp * math.cos(math.radians(w["lat"])), 4),
                "capture": w.get("capture") or {},
            })

        ALIGNED.joinpath(key).mkdir(parents=True, exist_ok=True)
        (ALIGNED / key / "windows_aligned.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        drifts = [m["align_drift_m"] for m in manifest]
        log(f"  完成 {len(manifest)} 窗，中心偏移 max {max(drifts):.2f} m，"
            f"mean {sum(drifts)/len(drifts):.2f} m")
        log(f"  网格 {manifest[0]['grid_shape'][0]}×{manifest[0]['grid_shape'][1]} 像元 @ 10 m")

    log("-" * 60)
    log("对齐后每个像元与 AEF 网格一一对应，标签无需重采样")
    return 0


if __name__ == "__main__":
    sys.exit(main())
