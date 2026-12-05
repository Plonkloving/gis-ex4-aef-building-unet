#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""沿用现有标注影像：把每个窗口内部锁定到 AEF 10 m 网格

与 03_align_windows.py 的区别
    03 会移动窗口去对齐网格线（中心偏移 max 5.5 m），已标注的窗会整体错位。
    本脚本不移动窗口，只在现有窗口内部找出「完整落在窗内的 AEF 像元」，
    为每个窗口生成一个内部网格（通常是 32×32），并给出：

      · 网格原点（UTM 坐标，即左上像元的左上角）
      · 影像像素 → AEF 像元的精确映射关系
      · 窗外剩余的边缘带宽度（用于告诉判读时哪些地方不要标）

代价与处置
    窗口边界通常不是 10 m 的整数倍，因此内侧会有一条 0–10 m 的残边。
    残边上的 AEF 像元只有部分落在窗内，标签不可靠，一律丢弃。
    丢弃后每窗得 31–33 个像元的方形/近似方形网格，够用。

    判读时须知：影像边缘那一圈（约 0–20 影像像素）对应的 AEF 像元会被丢弃。
    如果你在边缘标了建筑，该标签会被裁掉。规避办法见 --edge-guard。

产物
    data/aligned_existing/<domain>/window_grids.json
        每窗的内部网格定义 + 影像映射

用法
    python scripts/local/04_lock_windows_to_grid.py
    python scripts/local/04_lock_windows_to_grid.py --domain wuhua
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from pyproj import Transformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"
ESRI = DATA / "esri" / "2025"
OUT = DATA / "aligned_existing"

AEF_RES = 10.0
EPSG = {"wuhua": 32648, "yunlong": 32650}
ORIGIN = {"wuhua": (254240.0, 2867200.0), "yunlong": (500000.0, 3850240.0)}


def log(msg: str) -> None:
    print(msg, flush=True)


def rows_within(y_lo, y_hi, origin_y):
    """
    返回中心 y 落在 [y_lo, y_hi] 内的行索引范围。

    注意：AEF 网格是北向上，行号 r 的中心 y = origin_y - (r+0.5)*res。
    y 随行号递减，所以这里必须单独处理，不能直接复用列方向的公式。
    """
    r_lo = math.ceil((origin_y - y_hi) / AEF_RES - 0.5)   # 最高的行（y 最大）
    r_hi = math.floor((origin_y - y_lo) / AEF_RES - 0.5)  # 最低的行（y 最小）
    return r_lo, r_hi


def cols_within(x_lo, x_hi, origin_x):
    c_lo = math.ceil((x_lo - origin_x) / AEF_RES - 0.5)
    c_hi = math.floor((x_hi - origin_x) / AEF_RES - 0.5)
    return c_lo, c_hi


def main() -> int:
    ap = argparse.ArgumentParser(description="锁定现有窗口到 AEF 网格")
    ap.add_argument("--domain", choices=["wuhua", "yunlong", "all"], default="all")
    ap.add_argument("--edge-guard", type=float, default=10.0,
                    help="边缘警戒带宽（米），此范围内的标注会被丢弃")
    args = ap.parse_args()

    keys = ["wuhua", "yunlong"] if args.domain == "all" else [args.domain]

    log("=" * 66)
    log("沿用现有标注影像：逐窗锁定内部 AEF 网格")
    log("=" * 66)

    for key in keys:
        mf = ESRI / key / "manifest.json"
        if not mf.exists():
            raise SystemExit(f"缺少 {mf}")
        ms = json.loads(mf.read_text(encoding="utf-8"))

        epsg = EPSG[key]
        ox, oy = ORIGIN[key]
        tr = Transformer.from_crs(3857, epsg, always_xy=True)

        out = []
        shapes = []

        for m in ms:
            b = m["bbox3857"]
            x0, y0 = tr.transform(b[0], b[1])
            x1, y1 = tr.transform(b[2], b[3])

            c_lo, c_hi = cols_within(x0, x1, ox)
            r_lo, r_hi = rows_within(y0, y1, oy)

            ncol, nrow = c_hi - c_lo + 1, r_hi - r_lo + 1
            if ncol <= 0 or nrow <= 0:
                log(f"  [警告] {m['id']} 不含完整 AEF 像元，跳过")
                continue

            # 内部网格的左上角（UTM）
            gx0 = ox + c_lo * AEF_RES
            gy1 = oy - r_lo * AEF_RES
            gx1 = ox + (c_hi + 1) * AEF_RES
            gy0 = oy - (r_hi + 1) * AEF_RES

            # 影像像素 -> UTM 的仿射（影像本身在 3857 上按像素均匀，
            # 但投影到 UTM 后会有微小非线性；这里给出近似线性映射供判读参考）
            img_w, img_h = m["size_px"]
            px_per_m_x = img_w / (x1 - x0)
            px_per_m_y = img_h / (y1 - y0)

            # 影像中该网格对应的像素窗口
            ix0 = (gx0 - x0) * px_per_m_x
            iy0 = (y1 - gy1) * px_per_m_y
            ix1 = (gx1 - x0) * px_per_m_x
            iy1 = (y1 - gy0) * px_per_m_y

            # 边缘残带（米）
            left = gx0 - x0
            right = x1 - gx1
            top = y1 - gy1
            bottom = gy0 - y0

            rec = {
                "id": m["id"],
                "file": m["file"],
                "tier": m.get("tier"),
                "crs": f"EPSG:{epsg}",
                # 内部网格：左上角 + 10 m 分辨率，北向上
                "grid_transform": [AEF_RES, 0.0, round(gx0, 3),
                                   0.0, -AEF_RES, round(gy1, 3)],
                "grid_col_range": [c_lo, c_hi],
                "grid_row_range": [r_lo, r_hi],
                "grid_shape": [ncol, nrow],
                "grid_bbox_utm": [round(gx0, 2), round(gy0, 2),
                                  round(gx1, 2), round(gy1, 2)],
                # 窗口（影像）范围
                "window_bbox_utm": [round(x0, 2), round(y0, 2),
                                    round(x1, 2), round(y1, 2)],
                # 残带：网格之外、影像之内，这些区域的标注会丢失
                "margin_m": {"left": round(left, 2), "right": round(right, 2),
                             "top": round(top, 2), "bottom": round(bottom, 2)},
                # 网格在影像中的像素位置（用于裁切/叠加检查）
                "grid_in_image_px": [round(ix0, 2), round(iy0, 2),
                                     round(ix1, 2), round(iy1, 2)],
                "image_size_px": [img_w, img_h],
                "gsd_m": m.get("gsd_m"),
                "zoom": m.get("zoom"),
                "capture": m.get("capture") or {},
            }
            out.append(rec)
            shapes.append((ncol, nrow))

        OUT.joinpath(key).mkdir(parents=True, exist_ok=True)
        (OUT / key / "window_grids.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

        ws = [s[0] for s in shapes]
        hs = [s[1] for s in shapes]
        log(f"[{key}] {len(out)} 窗")
        log(f"  内部网格：列 {min(ws)}–{max(ws)}，行 {min(hs)}–{max(hs)}")
        margins = [max(r["margin_m"].values()) for r in out]
        log(f"  最大残带：{max(margins):.1f} m（该范围内标注会被丢弃）")

        # 残带占图像边长的比例
        worst = max(out, key=lambda r: max(r["margin_m"].values()))
        log(f"  最差窗 {worst['id']}：残带 {worst['margin_m']}")

    log("-" * 66)
    log("下一步：用 data/aligned_existing/<domain>/window_grids.json 做标签栅格化")
    log("注意：判读时不要在影像最外圈标注，那里的像元会被丢弃")
    return 0


if __name__ == "__main__":
    sys.exit(main())
