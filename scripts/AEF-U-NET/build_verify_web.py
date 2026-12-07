#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""云龙区制图抽样验证：抽取 600 个点并下载判读切片

要回答的问题
    map_yunlong_fewshot.py 算出微调后云龙区建筑占比 15.90%，
    但这只是模型的自我陈述。需要人工判读确认：
    图上标成建筑的地方，有多少真是建筑？

抽样设计
    抽样框：云龙区行政边界内、概率图有效（非 nodata）的 10 m 像元，
            共约 113.55 万个。
    方法：简单随机、等概率、不放回。
    规模：600 点（--n-points 可改）。
    种子：固定，写进 _sample_meta.json，保证可复现。

    均匀抽样保证「点落在预测为建筑的比例」等于「该类占全区面积的比例」，
    因此点级 2×2 表可直接读作面积口径的指标，不需面积加权。

    按预测建筑占比 15.9% 推算，600 点里约 95 个落在预测建筑上。
    据此精确率的 95% 置信区间约 ±10 个百分点——能判断量级
    （精确率是三成还是八成），不能定到小数点后两位。

判读载体
    每点取 320 m 见方、z18、约 648×648 的切片，
    与标注窗完全同规格（标注时也是 z18、320 m）。
    切片上烧录：中心十字、该 10 m 格子的方框、10 m 标尺。
    烧录进像素而非 CSS 叠加，判读时无法误关。

判读口径
    any（默认）：10 m 方框内能看到任何屋顶即判 1。
        快（4–6 秒/点），比训练标签的 30% 覆盖阈值宽松，
        算出的精确率会偏高几个百分点，报告里要写明。
    cover30：方框内屋顶覆盖 ≥30%，与训练标签严格一致，判读慢一倍。

产物
    verify/chips/p0001.jpg …     切片
    verify/index.html            逐点判读页
    verify/points_600.csv        点清单（含预测值）
    verify/points_600.gpkg       GIS 备份（QGIS 可判）
    verify/_sample_meta.json     种子、抽样框、预测占比

用法
    python build_verify_web.py                        # 600 点
    python build_verify_web.py --n-points 30 --dry-run    # 只抽样看统计
    python build_verify_web.py --resume              # 补缺失切片
    python build_verify_web.py --embed               # 单文件 HTML
"""

import argparse
import base64
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))

# 路径全部用字面常量，不做目录上溯拼接
PROB_TIF = Path("E:/GIS理论方法作业/EX4/scripts/AEF-U-NET/outputs/"
                "v12_aligned/map/yunlong_ft_n5_test_prob.tif")
BOUNDARY = Path("E:/GIS理论方法作业/EX4/data/boundary/"
                "yunlong_320303.geojson")
OUT_DIR = Path("E:/GIS理论方法作业/EX4/scripts/AEF-U-NET/outputs/"
               "v12_aligned/verify")
CHIP_SUBDIR = "chips"

# ---- 影像服务（与 02_fetch_esri_windows.py 同一份底图） ----
PROXY = os.environ.get("EX4_PROXY", "http://127.0.0.1:7897")
ALLOWED_HOSTS = {"server.arcgisonline.com"}
TILE_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}")
TILE_PX = 256
ZOOM = 18
CHIP_M = 320.0
E = 20037508.342789244

DEFAULT_SEED = 20261207
DEFAULT_N = 600
IGNORE_NODATA = -9999.0


def log(msg):
    print(msg, flush=True)


# ============================================================
# 网络（沿用 02 脚本的白名单与代理约定）
# ============================================================

def check_host(url):
    """
    仅允许白名单主机，拒绝环回与私网目标。

    代理地址由 EX4_PROXY 显式给出，是出口而非目标，
    因此只校验 url 的 host，不校验代理本身。
    """
    u = urlparse(url)
    if u.scheme not in ("http", "https"):
        raise SystemExit("非法协议：" + url)
    host = (u.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise SystemExit("主机不在白名单：" + host)
    if host in ("localhost", "127.0.0.1", "::1"):
        raise SystemExit("拒绝环回地址：" + host)


def http_get(url, timeout=40):
    import requests
    check_host(url)
    proxies = {"http": PROXY, "https": PROXY} if PROXY else None
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=timeout, proxies=proxies,
                             headers={"User-Agent": "EX4-course/1.0"})
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return b""
            log("    HTTP %d，重试 %d/3" % (r.status_code, attempt + 1))
        except Exception as exc:
            log("    请求异常 %s，重试 %d/3" % (type(exc).__name__, attempt + 1))
        time.sleep(2 + attempt * 2)
    return b""


# ============================================================
# 抽样
# ============================================================

def load_prob_and_mask():
    """
    读概率图，用行政边界裁出区内掩膜。

    边界是 WGS84 经纬度（坐标在 117°E / 34°N 量级，文件无 crs 字段），
    栅格是 EPSG:32650，必须先 transform_geom 投影；
    直接栅格化会得到全 False 的空掩膜。
    """
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom

    if not PROB_TIF.is_file():
        raise SystemExit("找不到概率图：" + str(PROB_TIF))
    if not BOUNDARY.is_file():
        raise SystemExit("找不到边界：" + str(BOUNDARY))

    with rasterio.open(PROB_TIF) as ds:
        prob = ds.read(1)
        meta = {"crs": ds.crs, "transform": ds.transform,
                "width": ds.width, "height": ds.height}

    with open(BOUNDARY, "r", encoding="utf-8") as f:
        data = json.load(f)
    geoms = [transform_geom("EPSG:4326", str(meta["crs"]), ft["geometry"])
             for ft in data["features"]]
    district = geometry_mask(
        geoms, out_shape=(meta["height"], meta["width"]),
        transform=meta["transform"], invert=True)

    valid = prob != IGNORE_NODATA
    return prob, meta, district & valid


def sample_points(prob, meta, mask, n, seed):
    """
    在掩膜内等概率抽 n 个像元，返回 [{id,row,col,prob,pred}, ...]。
    """
    cand = np.flatnonzero(mask.ravel())
    if cand.size < n:
        raise SystemExit("区内可用像元 %d 少于抽样数 %d" % (cand.size, n))

    rng = np.random.default_rng(seed)
    picked = rng.choice(cand, size=n, replace=False)

    w = meta["width"]
    pts = []
    for idx in np.sort(picked):
        r, c = divmod(int(idx), w)
        p = float(prob[r, c])
        pts.append({"id": "p%04d" % (len(pts) + 1),
                    "row": r, "col": c,
                    "prob": round(p, 4),
                    "pred": int(p >= 0.5)})
    return pts


def add_lonlat(pts, meta):
    """像素中心 → EPSG:32650 → WGS84 → Web 墨卡托（取瓦片用）。"""
    from rasterio.warp import transform as wtrans

    xs, ys = [], []
    for p in pts:
        x, y = meta["transform"] * (p["col"] + 0.5, p["row"] + 0.5)
        xs.append(x); ys.append(y)
    lons, lats = wtrans(str(meta["crs"]), "EPSG:4326", xs, ys)

    for p, x, y, lon, lat in zip(pts, xs, ys, lons, lats):
        p["x3850"] = float(x)
        p["y3850"] = float(y)
        p["lon"] = round(float(lon), 7)
        p["lat"] = round(float(lat), 7)
        p["mx"] = lon * E / 180.0
        p["my"] = (math.log(math.tan((90.0 + lat) * math.pi / 360.0))
                   / (math.pi / 180.0) * E / 180.0)
    return pts


# ============================================================
# 切片
# ============================================================

def mpp_3857(z):
    return 2 * E / (TILE_PX * (2 ** z))


def fetch_chip(p, cache_dir, zoom=ZOOM, chip_m=CHIP_M):
    """
    取以点为中心的 chip_m 见方切片。

    z18 的 Web 墨卡托米/像元约 0.597；换到地面尺度还要乘 cos(lat)
    （约 0.83），所以 320 m 地面边长约 648 px，与标注窗一致。
    切片跨 2–3 个瓦片，逐块下载后按全局像素坐标拼。
    """
    from PIL import Image
    import io as _io

    res_ground = mpp_3857(zoom) * math.cos(math.radians(p["lat"]))
    size_px = int(round(chip_m / res_ground))
    size_px = max(256, min(size_px, 1024))

    half = size_px / 2.0
    step = mpp_3857(zoom)
    x0, x1 = p["mx"] - half * step, p["mx"] + half * step
    y0, y1 = p["my"] + half * step, p["my"] - half * step

    n = 2 ** zoom

    def gx(x):
        return (x + E) / (2 * E) * n * TILE_PX

    def gy(y):
        return (E - y) / (2 * E) * n * TILE_PX

    px0, py0 = gx(x0), gy(y0)
    px1, py1 = gx(x1), gy(y1)

    # 瓦片范围必须覆盖「点上下左右各 half」的整块区域。
    # 早期版本直接用框的左上角 px0/py0 推 tx0/ty0，
    # 当点落在某瓦片顶部附近时（cy 只有几十像素），
    # 向上取 half（约 324 px）就越过 canvas 上边界，
    # crop 负坐标后 PIL 补黑，切片出现大片黑边。
    # 这里改用点本身的像素坐标 ± half 来定范围，保证裁剪框总在画布内。
    pcx, pcy = gx(p["mx"]), gy(p["my"])
    tx0 = int(math.floor((pcx - half) / TILE_PX))
    tx1 = int(math.floor((pcx + half - 1) / TILE_PX))
    ty0 = int(math.floor((pcy - half) / TILE_PX))
    ty1 = int(math.floor((pcy + half - 1) / TILE_PX))

    w = (tx1 - tx0 + 1) * TILE_PX
    h = (ty1 - ty0 + 1) * TILE_PX
    canvas = Image.new("RGB", (w, h), (32, 32, 32))

    missing = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            tile_file = Path(cache_dir) / ("%d_%d_%d.jpg" % (zoom, tx, ty))
            if tile_file.is_file() and tile_file.stat().st_size > 0:
                data = tile_file.read_bytes()
            else:
                data = http_get(TILE_URL.format(z=zoom, y=ty, x=tx))
                if data:
                    tile_file.write_bytes(data)
            if not data:
                missing += 1
                continue
            try:
                tile = Image.open(_io.BytesIO(data)).convert("RGB")
            except Exception:
                missing += 1
                continue
            canvas.paste(tile, ((tx - tx0) * TILE_PX, (ty - ty0) * TILE_PX))

    # 点在新画布中的位置，裁剪框以它为中心
    cx = pcx - tx0 * TILE_PX
    cy = pcy - ty0 * TILE_PX
    left = int(round(cx - half))
    top = int(round(cy - half))

    # 边界保护：正常情况下 left/top 应为 0 附近的正值，
    # 若仍超出（浮点取整误差），把画布向外扩到够用为止
    if left < 0 or top < 0 or left + size_px > w or top + size_px > h:
        need_l = max(0, -left)
        need_t = max(0, -top)
        need_r = max(0, left + size_px - w)
        need_b = max(0, top + size_px - h)
        big = Image.new("RGB", (w + need_l + need_r, h + need_t + need_b),
                        (32, 32, 32))
        big.paste(canvas, (need_l, need_t))
        canvas = big
        left += need_l
        top += need_t
        w, h = canvas.size

    chip = canvas.crop((left, top, left + size_px, top + size_px))
    return chip, size_px, missing


def burn_guides(chip, size_px, chip_m, scope="any"):
    """
    把中心十字、10 m 格子方框、标尺烧录进像素。

    scope="any"：方框实线，提示"看这一整块里有没有屋顶"。
    scope="cover30"：方框虚线，提示需要估方框内的占比。
    """
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(chip)
    cx = cy = size_px // 2

    box_px = max(8, int(round(10.0 / chip_m * size_px)))
    half = box_px // 2
    color = (255, 220, 0) if scope == "any" else (0, 220, 255)

    x_lo, y_lo = cx - half, cy - half
    x_hi, y_hi = cx + half, cy + half

    if scope == "any":
        draw.rectangle([x_lo, y_lo, x_hi, y_hi], outline=color, width=2)
    else:
        dash, gap = 6, 4
        x = x_lo
        while x < x_hi:
            draw.line([(x, y_lo), (min(x + dash, x_hi), y_lo)],
                      fill=color, width=2)
            draw.line([(x, y_hi), (min(x + dash, x_hi), y_hi)],
                      fill=color, width=2)
            x += dash + gap
        y = y_lo
        while y < y_hi:
            draw.line([(x_lo, y), (x_lo, min(y + dash, y_hi))],
                      fill=color, width=2)
            draw.line([(x_hi, y), (x_hi, min(y + dash, y_hi))],
                      fill=color, width=2)
            y += dash + gap

    # 十字画在方框外，避免遮住判读区域
    for a, b in (((cx - 18, cy), (x_lo - 3, cy)),
                 ((x_hi + 3, cy), (cx + 18, cy)),
                 ((cx, cy - 18), (cx, y_lo - 3)),
                 ((cx, y_hi + 3), (cx, cy + 18))):
        draw.line([a, b], fill=(255, 255, 255), width=1)

    # 左下角 10 m 标尺
    y_bar = size_px - 22
    x_bar = 18
    draw.line([(x_bar, y_bar), (x_bar + box_px, y_bar)],
              fill=(255, 220, 0), width=3)
    for xx in (x_bar, x_bar + box_px):
        draw.line([(xx, y_bar - 5), (xx, y_bar + 5)],
                  fill=(255, 220, 0), width=2)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((x_bar, y_bar - 18), "10 m", fill=(255, 220, 0), font=font,
              stroke_width=2, stroke_fill=(0, 0, 0))

    return chip


# ============================================================
# 网页
# ============================================================

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>云龙区制图抽样验证</title>
<style>
  :root { --bg:#1b1d22; --fg:#e8e8e8; --dim:#8b8f98;
          --yes:#2e9e5b; --no:#7a7f88; --unk:#c9962b; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font-family: "Segoe UI", "Microsoft YaHei", sans-serif; }
  header { padding:10px 18px; border-bottom:1px solid #333;
           display:flex; align-items:center; gap:18px; flex-wrap:wrap; }
  .stat { font-size:13px; color:var(--dim); }
  .stat b { color:var(--fg); font-size:16px; }
  #bar { flex:1 1 200px; height:8px; background:#2a2d34; border-radius:4px;
         overflow:hidden; }
  #barfill { height:100%; width:0%; background:#4a90d9; }
  main { display:flex; flex-direction:column; align-items:center;
         padding:14px; gap:12px; }
  #chip { max-width: min(76vh, 90vw); max-height: 76vh; display:block;
          border-radius:4px; }
  .btns { display:flex; gap:12px; flex-wrap:wrap; justify-content:center; }
  button { font-size:17px; padding:12px 26px; border-radius:8px;
           border:2px solid #3a3e46; background:#252830; color:var(--fg);
           cursor:pointer; }
  button:hover { border-color:#6a7080; }
  button.yes { border-color:var(--yes); }
  button.no  { border-color:var(--no); }
  button.unk { border-color:var(--unk); }
  .hint { font-size:12px; color:var(--dim); }
  #note { width:min(560px,90vw); padding:7px 10px; border-radius:6px;
          border:1px solid #3a3e46; background:#21242b; color:var(--fg);
          font-size:13px; }
  #progress { display:grid; grid-template-columns:repeat(60,1fr); gap:2px;
              width:min(760px,94vw); }
  #progress div { aspect-ratio:1; background:#2a2d34; border-radius:1px; }
  #progress div.y { background:var(--yes); }
  #progress div.n { background:#4a4e57; }
  #progress div.u { background:var(--unk); }
  #progress div.cur { outline:2px solid #fff; }
  #reveal { display:none; font-size:13px; color:var(--dim); }
  #reveal.on { display:block; }
  #done { display:none; padding:36px; text-align:center; }
  #done.on { display:block; }
</style>
</head>
<body>
<header>
  <span class="stat">第 <b id="cur">1</b> / <b id="total">600</b></span>
  <span class="stat">已判 <b id="done_n">0</b></span>
  <span class="stat">用时 <b id="elapsed">0:00</b></span>
  <div id="bar"><div id="barfill"></div></div>
  <button id="export" style="font-size:13px;padding:6px 14px">导出答案</button>
</header>

<main>
  <img id="chip" alt="">
  <div class="btns">
    <button class="yes" data-k="1">1 · 建筑</button>
    <button class="no"  data-k="0">0 · 非建筑</button>
    <button class="unk" data-k="2">2 · 无法判读</button>
    <button id="prev" style="font-size:13px;padding:8px 16px">← 上一题</button>
    <button id="toggle" style="font-size:13px;padding:8px 16px">显示预测</button>
  </div>
  <div id="reveal"></div>
  <input id="note" placeholder="备注（可选）：如「2025 新建」「影像有云」  按 n 聚焦，回车回主区">
  <div class="hint">键位：1 建筑 · 0 非建筑 · 2 无法判读 · ← 上一题 · n 备注</div>
  <div id="progress"></div>
</main>

<div id="done">
  <h2>已判完</h2>
  <p class="hint">点右上角「导出答案」下载 CSV，然后运行 eval_verify.py。</p>
</div>

<script>
const DATA = __DATA__;
const TOTAL = DATA.length;
const CHIP_SRC = __CHIP_SRC__;
const KEY = "yunlong_verify_v1";

let state = JSON.parse(localStorage.getItem(KEY) || "null");
if (!state || !state.answers) {
  state = { answers: {}, notes: {}, elapsed: {}, started: Date.now() };
}

function save() { localStorage.setItem(KEY, JSON.stringify(state)); }

function firstUnanswered() {
  for (let i = 0; i < TOTAL; i++) {
    if (!(DATA[i].id in state.answers)) return i;
  }
  return TOTAL - 1;
}
let idx = firstUnanswered();

function fmt(ms) {
  const s = Math.floor(ms / 1000);
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

function chipSrc(d) { return CHIP_SRC.replace("__ID__", d.id); }

function render() {
  const d = DATA[idx];
  document.getElementById("cur").textContent = idx + 1;
  document.getElementById("total").textContent = TOTAL;
  document.getElementById("chip").src = chipSrc(d);
  document.getElementById("note").value = state.notes[d.id] || "";

  let n = 0;
  for (const k in state.answers) n++;
  document.getElementById("done_n").textContent = n;
  document.getElementById("barfill").style.width = (n / TOTAL * 100) + "%";

  const rv = document.getElementById("reveal");
  if (state.answers[d.id] !== undefined) {
    rv.classList.add("on");
    rv.innerHTML = "本点模型预测：<b>" + (d.pred === 1 ? "建筑" : "非建筑") +
                   "</b>　概率 " + d.prob.toFixed(4) +
                   "　（你的判定：" + state.answers[d.id] + "）";
  } else {
    rv.classList.remove("on");
  }

  const prog = document.getElementById("progress");
  if (prog.children.length !== TOTAL) {
    prog.innerHTML = "";
    for (let i = 0; i < TOTAL; i++) prog.appendChild(document.createElement("div"));
  }
  for (let i = 0; i < TOTAL; i++) {
    const el = prog.children[i];
    const a = state.answers[DATA[i].id];
    el.className = a === undefined ? "" : (a === 1 ? "y" : a === 0 ? "n" : "u");
    if (i === idx) el.className += " cur";
  }

  document.getElementById("done").classList.toggle("on", n >= TOTAL);
}

function record(k) {
  const d = DATA[idx];
  state.answers[d.id] = k;
  state.notes[d.id] = document.getElementById("note").value;
  state.elapsed[d.id] = Date.now() - state.started;
  save();
  if (idx < TOTAL - 1) idx++;
  render();
}

document.querySelectorAll("button[data-k]").forEach(b => {
  b.onclick = () => record(parseInt(b.dataset.k, 10));
});

document.getElementById("prev").onclick = () => { if (idx > 0) { idx--; render(); } };

document.getElementById("toggle").onclick = () => {
  const d = DATA[idx];
  const rv = document.getElementById("reveal");
  if (rv.classList.contains("on")) { rv.classList.remove("on"); }
  else {
    rv.classList.add("on");
    rv.innerHTML = "本点模型预测：<b>" + (d.pred === 1 ? "建筑" : "非建筑") +
                   "</b>　概率 " + d.prob.toFixed(4);
  }
};

document.getElementById("note").oninput = () => {
  state.notes[DATA[idx].id] = document.getElementById("note").value;
  save();
};
document.getElementById("note").onkeydown = (e) => {
  if (e.key === "Enter") { e.preventDefault(); document.getElementById("note").blur(); }
  e.stopPropagation();
};

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "1") record(1);
  else if (e.key === "0") record(0);
  else if (e.key === "2") record(2);
  else if (e.key === "ArrowLeft") { if (idx > 0) { idx--; render(); } }
  else if (e.key === "n") { e.preventDefault(); document.getElementById("note").focus(); }
});

document.getElementById("export").onclick = () => {
  const rows = ["id,verified,note,elapsed_ms"];
  for (const d of DATA) {
    const a = state.answers[d.id];
    if (a === undefined) continue;
    const note = (state.notes[d.id] || "").replace(/,/g, "，").replace(/"/g, "");
    rows.push([d.id, a, note, state.elapsed[d.id] || 0].join(","));
  }
  const blob = new Blob(["\ufeff" + rows.join("\n")], {type: "text/csv"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "answers.csv";
  a.click();
};

setInterval(() => {
  document.getElementById("elapsed").textContent = fmt(Date.now() - state.started);
}, 1000);

render();
</script>
</body>
</html>
"""


def write_html(pts, out_html, embed=False):
    """
    生成判读页。

    embed=True：切片以 base64 内嵌成自包含单文件，双击可开、
                不依赖同目录资源，代价是文件约 30 MB。
    embed=False：引用本地切片目录，需连同该目录一起拷走。
                 图片地址用占位符 __ID__ 在运行时拼出。
    """
    if embed:
        items = []
        for p in pts:
            f = OUT_DIR / CHIP_SUBDIR / ("%s.jpg" % p["id"])
            b64 = ""
            if f.is_file():
                b64 = base64.b64encode(f.read_bytes()).decode("ascii")
            items.append({"id": p["id"], "pred": p["pred"],
                          "prob": p["prob"], "b64": b64})
        src_js = '"data:image/jpeg;base64," + d.b64'
    else:
        items = [{"id": p["id"], "pred": p["pred"], "prob": p["prob"]}
                 for p in pts]
        # 生成模板串，由 JS 的 chipSrc() 把 __ID__ 替换成点号。
        # 不能在这里直接拼 d.id：这段赋值发生在模块作用域，
        # 那时还没有 d，拼出来的路径是死字符串。
        src_js = '"%s/__ID__.jpg"' % CHIP_SUBDIR

    html = HTML_TEMPLATE.replace("__DATA__",
                                 json.dumps(items, ensure_ascii=False))
    html = html.replace("__CHIP_SRC__", src_js)
    out_html.write_text(html, encoding="utf-8")


# ============================================================
# 产物
# ============================================================

def write_csv(pts, path):
    rows = ["id,row,col,pred,prob,lon,lat"]
    for p in pts:
        rows.append("%s,%d,%d,%d,%.4f,%.7f,%.7f"
                    % (p["id"], p["row"], p["col"], p["pred"],
                       p["prob"], p["lon"], p["lat"]))
    path.write_text("\ufeff" + "\n".join(rows) + "\n", encoding="utf-8")


def write_gpkg(pts, path):
    """
    写一份 GIS 点层，作为网页判读的备份路径。

    若浏览器出问题，可在 QGIS 里对同一批点判读，填 verified 列
    （1/0/2）后由 eval_verify.py 读取，格式与网页导出 CSV 一致。
    """
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError:
        log("[跳过] 未安装 geopandas，不写 gpkg；CSV 已足够重建点位")
        return

    rows = []
    for p in pts:
        rows.append({"id": p["id"], "row": p["row"], "col": p["col"],
                     "pred": p["pred"], "prob": p["prob"],
                     "verified": None, "note": ""})
    gdf = gpd.GeoDataFrame(
        rows, geometry=[Point(p["lon"], p["lat"]) for p in pts],
        crs="EPSG:4326")
    gdf.to_file(path, driver="GPKG", layer="verify_points")
    log("GIS 备份 " + str(path))


def main():
    ap = argparse.ArgumentParser(description="云龙区制图抽样验证：生成判读页")
    ap.add_argument("--n-points", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--scope", choices=["any", "cover30"], default="any",
                    help="判读口径。any=格内有屋顶（默认，快）；"
                         "cover30=覆盖≥30%%（与训练标签一致，慢）")
    ap.add_argument("--zoom", type=int, default=ZOOM)
    ap.add_argument("--embed", action="store_true",
                    help="切片 base64 内嵌成单文件 HTML（约 30 MB）")
    ap.add_argument("--resume", action="store_true",
                    help="复用已下载切片，只补缺失")
    ap.add_argument("--dry-run", action="store_true",
                    help="只抽样并打印统计，不下载、不生成网页")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chip_dir = OUT_DIR / CHIP_SUBDIR
    cache_dir = OUT_DIR / "_tilecache"
    chip_dir.mkdir(exist_ok=True)
    cache_dir.mkdir(exist_ok=True)

    log("=" * 66)
    log("云龙区抽样验证  n=%d  seed=%d  口径=%s"
        % (args.n_points, args.seed, args.scope))
    log("=" * 66)

    prob, meta, mask = load_prob_and_mask()
    log("概率图 %d x %d  区内有效像元 %d (%.2f km²)"
        % (meta["width"], meta["height"], int(mask.sum()),
           mask.sum() * 1e-4))

    pts = sample_points(prob, meta, mask, args.n_points, args.seed)
    pts = add_lonlat(pts, meta)

    n_pred = sum(p["pred"] for p in pts)
    built_frac = float((prob[mask] >= 0.5).mean())
    log("抽样 %d 点，其中预测为建筑 %d (%.1f%%)"
        % (len(pts), n_pred, n_pred / len(pts) * 100))
    log("区内实际建筑占比 %.2f%%（模型自述）" % (built_frac * 100))

    if n_pred:
        half = 1.96 * math.sqrt(0.25 / n_pred)
        log("精确率 95%% 置信区间半宽约 ±%.1f 个百分点（按 %d 个正样本估）"
            % (half * 100, n_pred))

    meta_out = {
        "n_points": len(pts),
        "seed": args.seed,
        "scope": args.scope,
        "zoom": args.zoom,
        "chip_ground_m": CHIP_M,
        "district_pixels": int(mask.sum()),
        "district_km2": round(float(mask.sum()) * 1e-4, 2),
        "pred_built_count": n_pred,
        "pred_built_frac_in_sample": round(n_pred / len(pts), 4),
        "district_built_frac_model": round(built_frac, 4),
        "prob_tif": str(PROB_TIF),
        "note": ("抽样框为云龙区边界内的有效像元，均匀随机。"
                 "口径 any：10 m 格内有任何屋顶即判建筑。"),
    }
    (OUT_DIR / "_sample_meta.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = OUT_DIR / ("points_%d.csv" % len(pts))
    write_csv(pts, csv_path)
    log("点清单 " + csv_path.name)

    if args.dry_run:
        log("[dry-run] 不下载切片、不生成网页")
        return 0

    log("-" * 66)
    log("下载判读切片（z%d，%.0f m 见方）…" % (args.zoom, CHIP_M))
    ok = skip = fail = 0
    t0 = time.time()
    for i, p in enumerate(pts, 1):
        dst = chip_dir / ("%s.jpg" % p["id"])
        if args.resume and dst.is_file() and dst.stat().st_size > 1024:
            skip += 1
            continue
        try:
            chip, size_px, missing = fetch_chip(p, cache_dir, zoom=args.zoom)
            chip = burn_guides(chip, size_px, CHIP_M, scope=args.scope)
            chip.save(dst, "JPEG", quality=78, optimize=True)
            ok += 1
        except Exception as exc:
            log("  %s 失败：%s" % (p["id"], type(exc).__name__))
            fail += 1
        if i % 50 == 0:
            rate = (time.time() - t0) / max(1, ok)
            log("  进度 %d/%d  成功 %d  跳过 %d  失败 %d  剩余约 %.0f 分钟"
                % (i, len(pts), ok, skip, fail,
                   rate * (len(pts) - i) / 60))
        time.sleep(0.25)

    log("切片完成：成功 %d  跳过 %d  失败 %d（%.1f 分钟）"
        % (ok, skip, fail, (time.time() - t0) / 60))

    out_html = OUT_DIR / "index.html"
    write_html(pts, out_html, embed=args.embed)
    log("判读页 %s  (%.1f MB)" % (out_html, out_html.stat().st_size / 1e6))

    gpkg_path = OUT_DIR / ("points_%d.gpkg" % len(pts))
    write_gpkg(pts, gpkg_path)

    log("=" * 66)
    log("下一步")
    log("  1. 打开 %s" % out_html)
    log("  2. 逐点判 1/0/2，浏览器自动保存进度")
    log("  3. 判完点「导出答案」，得到 answers.csv")
    log("  4. python eval_verify.py --answers <该 csv>")
    log("=" * 66)
    return 0


if __name__ == "__main__":
    sys.exit(main())
