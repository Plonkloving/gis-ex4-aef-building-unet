#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抓取 Esri World Imagery 标注窗影像（供 labelme 判读）

为什么按窗下载而不是整区
    标注只需要有限的连续窗，整区下载既慢又放大版权风险。
    修订稿要求「每块内选约 320 m 连续标注窗」，本脚本按此尺度出图。

时相说明（重要）
    Esri 当前底图并非 2024 年影像。经 metadata 服务核实：
      五华中心 2025-04-10（WV03）、五华北 2024-03-25、云龙 2025-10-22（WV02）
    Wayback 2024 各版快照内实际影像为 2020–2023 年，也没有 2024 年。
    因此与 AEF 2024 存在约 1–1.5 年时差。本脚本对每个窗口单独调用
    identify 接口记录真实拍摄日期，写入清单，便于在报告中逐窗声明。

步骤
    1) overview  下载 z13 概览，用于计算建成区得分
    2) select    按得分分层选窗（间距约束、区内约束）
    3) download  按窗下载高清瓦片，拼接裁剪为 PNG，写清单
    4) all       依次执行

用法
    python scripts/local/02_fetch_esri_windows.py --step all
    python scripts/local/02_fetch_esri_windows.py --step select --n-wuhua 48
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import requests
from PIL import Image
from shapely.geometry import shape, Point, box
from shapely.ops import transform as shp_transform

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"
OUT_ROOT = DATA / "esri" / "2025"

# ---- 网络与安全 ----
PROXY = os.environ.get("EX4_PROXY", "http://127.0.0.1:7897")
ALLOWED_HOSTS = {"server.arcgisonline.com"}
TILE_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}")
IDENTIFY_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                "World_Imagery/MapServer/identify")

# ---- 尺度参数 ----
WINDOW_GROUND_M = 320.0      # 标注窗地面边长（米）
OVERVIEW_Z = 13
TILE_PX = 256
R = 6378137.0
E = math.pi * R

# 每区缩放级别。
# 关键：两区必须用「相同地面分辨率」出图，否则标注窗像元尺度不一致，
# 跨域对比时模型看到的建筑尺度不同，会污染迁移结论。
# 云龙 Esri 原生最高约 0.50 m，取 z18（约 0.49 m）作为两区共同尺度；
# 五华虽有 0.31 m 原生影像，也一律降到 z18，保证两区同尺度。
ZOOM = {"wuhua": 18, "yunlong": 18}

DISTRICTS = {
    "wuhua": {"cn": "五华区", "bnd": DATA / "boundary/wuhua_530102.geojson",
              "n_windows": 48},
    "yunlong": {"cn": "云龙区", "bnd": DATA / "boundary/yunlong_320303.geojson",
                "n_windows": 24},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================
# 坐标与瓦片
# ============================================================

def lonlat_to_3857(lon: float, lat: float) -> tuple[float, float]:
    x = lon * E / 180.0
    y = math.log(math.tan((90.0 + lat) * math.pi / 360.0)) / (math.pi / 180.0) * E / 180.0
    return x, y


def to_3857_from_4326_geom(geom):
    return shp_transform(lambda x, y, z=None: lonlat_to_3857(x, y), geom)


def mpp_3857(z: int) -> float:
    """该层级下 Web 墨卡托投影米/像元。"""
    return 2 * E / (TILE_PX * (2 ** z))


def ground_res(z: int, lat: float) -> float:
    return mpp_3857(z) * math.cos(math.radians(lat))


def load_boundary(key: str):
    d = json.loads(DISTRICTS[key]["bnd"].read_text(encoding="utf-8"))
    feats = d.get("features", [])
    geoms = [shape(f["geometry"]) for f in feats]
    g = geoms[0] if len(geoms) == 1 else geoms[0].union(geoms[1:])
    return g


def check_host(url: str) -> None:
    """仅允许白名单主机，拒绝环回/私网目标（代理地址由用户显式指定）。"""
    u = urlparse(url)
    if u.scheme not in ("http", "https"):
        raise SystemExit(f"[网络守卫] 非法协议：{url}")
    host = (u.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise SystemExit(f"[网络守卫] 主机不在白名单：{host}")
    if host in ("localhost", "127.0.0.1", "::1") or host.startswith("10.") \
            or host.startswith("192.168.") or host.startswith("172."):
        raise SystemExit(f"[网络守卫] 拒绝内网地址：{host}")


def http_get(url: str, params: dict | None = None, timeout: int = 40) -> bytes:
    check_host(url)
    proxies = {"http": PROXY, "https": PROXY} if PROXY else None
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=timeout,
                             proxies=proxies, headers={"User-Agent": "EX4-course/1.0"})
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return b""
            log(f"    HTTP {r.status_code}，重试 {attempt+1}/3")
        except requests.RequestException as exc:
            log(f"    请求异常 {type(exc).__name__}，重试 {attempt+1}/3")
        time.sleep(2 + attempt * 2)
    return b""


def fetch_tile(z: int, x: int, y: int, cache: Path) -> np.ndarray | None:
    """取瓦片（带磁盘缓存），返回 256x256x3。"""
    fp = cache / f"{z}_{x}_{y}.jpg"
    if fp.exists() and fp.stat().st_size > 500:
        data = fp.read_bytes()
    else:
        url = TILE_URL.format(z=z, y=y, x=x)
        data = http_get(url)
        if not data:
            return None
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(data)
    try:
        return np.asarray(Image.open(__import__("io").BytesIO(data)).convert("RGB"))
    except Exception:
        return None


def tile_range_for_bbox(x0, y0, x1, y1, z):
    """返回覆盖 3857 bbox 的瓦片范围与像素偏移。"""
    n = 2 ** z
    def gx(x): return (x + E) / (2 * E) * n * TILE_PX
    def gy(y): return (E - y) / (2 * E) * n * TILE_PX
    px0, px1 = gx(x0), gx(x1)
    py0, py1 = gy(y1), gy(y0)          # y1 在北，对应较小行号
    tx0, tx1 = int(math.floor(px0 / TILE_PX)), int(math.floor((px1 - 1) / TILE_PX))
    ty0, ty1 = int(math.floor(py0 / TILE_PX)), int(math.floor((py1 - 1) / TILE_PX))
    return (tx0, tx1, ty0, ty1), (px0, py0, px1, py1)


def mosaic_bbox(bbox3857, z: int, cache: Path) -> tuple[np.ndarray, tuple]:
    """下载覆盖 bbox 的瓦片并拼成整块图，返回 (数组, 该数组左上角全局像素坐标)。"""
    (tx0, tx1, ty0, ty1), (px0, py0, px1, py1) = tile_range_for_bbox(*bbox3857, z)
    w = (tx1 - tx0 + 1) * TILE_PX
    h = (ty1 - ty0 + 1) * TILE_PX
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    got = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            t = fetch_tile(z, tx, ty, cache)
            if t is None:
                continue
            canvas[(ty - ty0) * TILE_PX:(ty - ty0 + 1) * TILE_PX,
                   (tx - tx0) * TILE_PX:(tx - tx0 + 1) * TILE_PX] = t
            got += 1
    total = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
    if got < total:
        log(f"    [警告] 瓦片缺失 {total-got}/{total}")
    return canvas, (tx0 * TILE_PX, ty0 * TILE_PX)


# ============================================================
# 步骤 1：概览
# ============================================================

def step_overview(keys) -> None:
    cache = OUT_ROOT / "_tilecache"
    for key in keys:
        dist = DISTRICTS[key]
        g = to_3857_from_4326_geom(load_boundary(key))
        b = g.bounds
        log(f"[{key}] 概览 z{OVERVIEW_Z}，范围 {b}")
        canvas, origin = mosaic_bbox(b, OVERVIEW_Z, cache)
        out = OUT_ROOT / key / "overview_z13.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(canvas).save(out)
        meta = {"z": OVERVIEW_Z, "origin_px": list(origin), "bbox3857": list(b),
                "size": [canvas.shape[1], canvas.shape[0]]}
        (OUT_ROOT / key / "overview_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"  已保存 {out.name}  {canvas.shape[1]}x{canvas.shape[0]}")


# ============================================================
# 步骤 2：选窗
# ============================================================

def builtup_score(img: np.ndarray) -> float:
    """
    建成区得分。

    早期版本用「低绿度 + 纹理」组合，但 tex.mean()*8 在 z13 尺度上极易饱和到 1.0，
    导致所有候选同分、选点退化为「离得远就选」，出现过把山区当建成区的严重偏差。
    这里改为更稳的组合，并对每一项做合理的归一化区间：
      · 非植被比例：绿色占优的像元比例越低，越可能是建成区
      · 亮度：建成区通常比植被/水体亮
      · 局部对比度：用标准差而非梯度均值，避免小纹理累加饱和
    """
    a = img.astype(np.float32) / 255.0
    Rc, Gc, Bc = a[..., 0], a[..., 1], a[..., 2]

    # 植被指数：绿色显著高于红色与蓝色
    veg_idx = (Gc - 0.5 * Rc - 0.5 * Bc)
    veg_frac = float(np.clip((veg_idx > 0.04).mean(), 0, 1))

    gray = 0.299 * Rc + 0.587 * Gc + 0.114 * Bc
    bright = float(np.clip((gray.mean() - 0.25) / 0.45, 0, 1))
    contrast = float(np.clip(gray.std() / 0.18, 0, 1))

    return float(np.clip((1 - veg_frac) * 0.55 + bright * 0.25 + contrast * 0.20, 0, 1))


def step_select(keys, n_override=None) -> None:
    for key in keys:
        dist = DISTRICTS[key]
        meta = json.loads((OUT_ROOT / key / "overview_meta.json").read_text("utf-8"))
        img = np.asarray(Image.open(OUT_ROOT / key / "overview_z13.png").convert("RGB"))
        g = to_3857_from_4326_geom(load_boundary(key))
        minx, miny, maxx, maxy = g.bounds

        z = OVERVIEW_Z
        mpp = mpp_3857(z)
        ox, oy = meta["origin_px"]

        # 400 m 网格（3857 投影米）
        step = 400.0
        nx = int((maxx - minx) // step)
        ny = int((maxy - miny) // step)
        cands = []
        for i in range(nx):
            for j in range(ny):
                cx = minx + (i + 0.5) * step
                cy = miny + (j + 0.5) * step
                if not g.contains(Point(cx, cy)):
                    continue
                # 该格中心在概览图中的像素
                px = int((cx + E) / (2 * E) * (2 ** z) * TILE_PX - ox)
                py = int((E - cy) / (2 * E) * (2 ** z) * TILE_PX - oy)
                half = int(step / 2 / mpp)
                if px - half < 0 or py - half < 0 or \
                        px + half >= img.shape[1] or py + half >= img.shape[0]:
                    continue
                patch = img[py - half:py + half, px - half:px + half]
                if patch.size == 0:
                    continue
                cands.append({"cx3857": cx, "cy3857": cy,
                              "score": builtup_score(patch)})

        cands.sort(key=lambda c: -c["score"])
        target = n_override or dist["n_windows"]

        n = len(cands)
        if n == 0:
            log(f"  [警告] {key} 无候选")
            continue

        # 按得分三分位分层，再按配额分层抽样：
        #   建成区 40% / 一般 40% / 稀疏边缘 20%
        # 早期版本用「高分优先 + 低分兜底」，实际会让窗全挤在高分城南片区，
        # 丢失城郊与边缘样本，导致模型只见过城区建筑。
        tiers = [
            ("高密度建成区", cands[: int(n * 0.33)], 0.40),
            ("一般城区/城郊", cands[int(n * 0.33): int(n * 0.67)], 0.40),
            ("稀疏/边缘", cands[int(n * 0.67):], 0.20),
        ]

        chosen = []
        min_gap = 900.0

        def far_enough(c, gap):
            return all(math.hypot(c["cx3857"] - s["cx3857"],
                                  c["cy3857"] - s["cy3857"]) >= gap
                       for s in chosen)

        for tier_name, pool, frac in tiers:
            quota = max(1, int(round(target * frac)))
            got = 0
            for c in pool:
                if got >= quota:
                    break
                if far_enough(c, min_gap):
                    c["tier"] = tier_name
                    chosen.append(c)
                    got += 1
            # 该层不足配额时放宽间距再试
            if got < quota:
                for c in pool:
                    if got >= quota:
                        break
                    if c in chosen:
                        continue
                    if far_enough(c, min_gap * 0.55):
                        c["tier"] = tier_name
                        chosen.append(c)
                        got += 1
            log(f"    {tier_name}: 配额 {quota}，选到 {got}")

        # 仍不足目标数则从全池按间距补齐
        if len(chosen) < target:
            for c in cands:
                if len(chosen) >= target:
                    break
                if c in chosen:
                    continue
                if far_enough(c, min_gap * 0.45):
                    c.setdefault("tier", "补齐")
                    chosen.append(c)

        # 转回经纬度，编号
        out = []
        for idx, c in enumerate(chosen, 1):
            lon = c["cx3857"] / E * 180.0
            lat = math.degrees(2 * math.atan(math.exp(c["cy3857"] / E * math.pi)) - math.pi / 2)
            out.append({"id": f"{key}_w{idx:02d}", "lon": lon, "lat": lat,
                        "score": round(c["score"], 4),
                        "center3857": [round(c["cx3857"], 2), round(c["cy3857"], 2)]})

        # 分层标签（按得分三分位）
        scores = sorted([o["score"] for o in out], reverse=True)
        if scores:
            hi = scores[int(len(scores) * 0.33)]
            lo = scores[int(len(scores) * 0.67)]
            for o in out:
                o["tier"] = ("高密度建成区" if o["score"] >= hi
                             else "一般城区/城郊" if o["score"] >= lo
                             else "稀疏/边缘")

        (OUT_ROOT / key / "windows.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"[{key}] 选中 {len(out)} 窗（候选 {len(cands)}）")
        for t in ("高密度建成区", "一般城区/城郊", "稀疏/边缘"):
            n = sum(1 for o in out if o["tier"] == t)
            log(f"    {t}: {n}")


# ============================================================
# 步骤 3：按窗下载
# ============================================================

def query_date(lon: float, lat: float) -> dict:
    """查询该点影像拍摄日期与分辨率。"""
    params = {
        "geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint",
        "sr": "4326", "layers": "0", "tolerance": "1",
        "mapExtent": f"{lon-0.01},{lat-0.01},{lon+0.01},{lat+0.01}",
        "imageDisplay": "400,400,96", "returnGeometry": "false", "f": "json",
    }
    raw = http_get(IDENTIFY_URL, params=params)
    if not raw:
        return {}
    try:
        d = json.loads(raw)
        rs = d.get("results", [])
        if not rs:
            return {}
        a = rs[0].get("attributes", {})
        return {"date": a.get("DATE (YYYYMMDD)"),
                "res_m": a.get("RESOLUTION (M)"),
                "sensor": a.get("DESCRIPTION"),
                "source": a.get("SOURCE")}
    except Exception:
        return {}


def step_download(keys) -> None:
    cache = OUT_ROOT / "_tilecache"
    for key in keys:
        wf = OUT_ROOT / key / "windows.json"
        if not wf.exists():
            raise SystemExit(f"缺少 {wf}，请先执行 --step select")
        windows = json.loads(wf.read_text("utf-8"))
        z = ZOOM[key]
        outdir = OUT_ROOT / key / "images"
        outdir.mkdir(parents=True, exist_ok=True)
        manifest = []

        for w in windows:
            lon, lat = w["lon"], w["lat"]
            gr = ground_res(z, lat)
            gsd = gr
            half_ground = WINDOW_GROUND_M / 2.0
            half_proj = half_ground / math.cos(math.radians(lat))
            cx, cy = lonlat_to_3857(lon, lat)
            bbox = (cx - half_proj, cy - half_proj, cx + half_proj, cy + half_proj)

            canvas, origin = mosaic_bbox(bbox, z, cache)
            mpp = mpp_3857(z)

            # 裁剪到精确窗口
            px0 = (bbox[0] + E) / (2 * E) * (2 ** z) * TILE_PX - origin[0]
            py0 = (E - bbox[3]) / (2 * E) * (2 ** z) * TILE_PX - origin[1]
            px1 = (bbox[2] + E) / (2 * E) * (2 ** z) * TILE_PX - origin[0]
            py1 = (E - bbox[1]) / (2 * E) * (2 ** z) * TILE_PX - origin[1]
            ix0, iy0 = int(round(px0)), int(round(py0))
            ix1, iy1 = int(round(px1)), int(round(py1))
            ix0, iy0 = max(0, ix0), max(0, iy0)
            ix1 = min(canvas.shape[1], ix1)
            iy1 = min(canvas.shape[0], iy1)
            crop = canvas[iy0:iy1, ix0:ix1]
            if crop.size == 0:
                log(f"  [跳过] {w['id']} 裁剪为空")
                continue

            name = f"{w['id']}.png"
            Image.fromarray(crop).save(outdir / name)

            # 记录该裁剪块的真实地理范围（3857）
            gx0 = origin[0] + ix0
            gy0 = origin[1] + iy0
            bx0 = gx0 / (2 ** z * TILE_PX) * 2 * E - E
            by1 = E - gy0 / (2 ** z * TILE_PX) * 2 * E
            bx1 = bx0 + crop.shape[1] * mpp
            by0 = by1 - crop.shape[0] * mpp

            d = query_date(lon, lat)
            manifest.append({
                "id": w["id"], "file": name,
                "size_px": [crop.shape[1], crop.shape[0]],
                "zoom": z,
                "gsd_m": round(gsd, 4),
                "window_ground_m": WINDOW_GROUND_M,
                "crs": "EPSG:3857",
                "bbox3857": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
                "center_lonlat": [round(lon, 6), round(lat, 6)],
                "tier": w.get("tier"),
                "builtup_score": w.get("score"),
                "capture": d,
            })
            log(f"  {w['id']}  {crop.shape[1]}x{crop.shape[0]}  "
                f"日期 {d.get('date')}  {d.get('sensor')}")

        (OUT_ROOT / key / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"[{key}] 完成 {len(manifest)} 窗 → {outdir}")


# ============================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="抓取 Esri 标注窗影像")
    ap.add_argument("--step", choices=["overview", "select", "download", "all"],
                    default="all")
    ap.add_argument("--domain", choices=["wuhua", "yunlong", "all"], default="all")
    ap.add_argument("--n-wuhua", type=int, default=None)
    ap.add_argument("--n-yunlong", type=int, default=None)
    args = ap.parse_args()

    keys = ["wuhua", "yunlong"] if args.domain == "all" else [args.domain]
    if args.domain == "all":
        if args.n_wuhua:
            DISTRICTS["wuhua"]["n_windows"] = args.n_wuhua
        if args.n_yunlong:
            DISTRICTS["yunlong"]["n_windows"] = args.n_yunlong

    log("=" * 60)
    log("Esri World Imagery 标注窗抓取")
    log(f"代理 {PROXY}  窗口 {WINDOW_GROUND_M:.0f} m")
    log("=" * 60)

    if args.step in ("overview", "all"):
        step_overview(keys)
    if args.step in ("select", "all"):
        step_select(keys)
    if args.step in ("download", "all"):
        step_download(keys)

    log("-" * 60)
    log("注意：Esri 当前底图与 AEF 2024 存在约 1–1.5 年时差，"
        "每窗实际日期见 manifest.json 的 capture 字段")
    return 0


if __name__ == "__main__":
    sys.exit(main())
