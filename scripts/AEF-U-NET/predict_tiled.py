#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分块推理：把全区切成条带，逐块推理并落盘，支持中断续跑

为什么需要分块
    全区 8192 × 16384 像元，即使 stride=32 也有 13 万个滑窗。
    单进程连续跑 5 分钟以上在本机环境会被强行终止，
    导致概率累积缓冲全部丢失。

    改为按行切条带：每次只处理 --rows 行（默认 512），
    把该条带的概率图写成独立 .npy，已存在的条带自动跳过。
    全部条带完成后合并为最终 GeoTIFF。

    这样即使中途被终止，重跑命令即可从断点继续。

产物
    outputs/<run>/map/_tiles/wuhua_r0000.npy   各条带概率（float16 节省空间）
    outputs/<run>/map/wuhua_binary.tif          合并后的二值图
    outputs/<run>/map/wuhua_prob.tif            合并后的概率图

用法
    python predict_tiled.py --run v12 --domain wuhua            # 全部条带
    python predict_tiled.py --run v12 --domain wuhua --rows 512
    python predict_tiled.py --run v12 --domain wuhua --merge-only  # 仅合并
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from aef_dataset import DATA_DIR, load_arrays  # noqa: E402
from modeling.aef_unet import AEFUNet        # noqa: E402

AEF_TIF = {
    "wuhua": os.path.join(HERE, "..", "..", "data", "aef", "2024", "48N",
                          "aef_2024_wuhua_mosaic.tif"),
    # 云龙用官方 VRT（北向上），与 07_rebuild_dataset 构建训练集、
    # 与 predict_cross_domain 的零样本推理读同一份像素。
    # 原始 tif 是南向上，混用会让制图结果与训练数据对不上。
    "yunlong": os.path.join(HERE, "..", "..", "data", "aef", "2024", "50N",
                            "xjfj00v47wpupxe7y-0000000000-0000000000.vrt"),
}


def log(msg):
    print("[" + time.strftime("%H:%M:%S") + "] " + msg, flush=True)


def build_model(run_dir, device, weights=None):
    """
    重建模型并加载权重。

    weights 为空时读 run_dir/best.pth（常规训练产物）；
    传入路径时用它覆盖权重文件——微调权重存在单独的
    fewshot/n<N>_<tag>/best.pth，结构仍沿用源模型的 config.json。
    """
    cfg = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))
    a, info = cfg["args"], cfg["data_info"]
    kw = {
        "in_channels": info.get("in_channels", 64),
        "n_classes": info.get("n_classes", 2),
        "proj_channels": a.get("proj_channels", 32),
        "base_channels": a.get("base_channels", 64),
        "input_dropout": a.get("input_dropout", 0.0),
        "block_dropout": a.get("block_dropout", 0.0),
        "depth": a.get("depth", 4),
    }
    m = AEFUNet(**kw).to(device)
    ck_path = weights if weights else os.path.join(run_dir, "best.pth")
    ck = torch.load(ck_path, map_location=device, weights_only=True)
    m.load_state_dict(ck.get("state_dict", ck))
    m.eval()
    ft = ck.get("finetune") or {}
    log("模型 %s  %.2fM  epoch %s  val_iou %s"
        % (kw, m.n_params() / 1e6, ck.get("epoch"), ck.get("val_iou")))
    if ft:
        log("  微调权重：%s 窗  lr %g  %d epoch  目标域 IoU %s"
            % (ft.get("n_windows"), ft.get("lr", 0), ft.get("epochs", 0),
               ck.get("target_iou")))
    return m, kw


def run_tiles(run_dir, domain, device, patch, stride, batch, rows_per_tile,
              weights=None, out_name=None):
    import rasterio
    from rasterio.windows import Window

    tif = os.path.abspath(AEF_TIF[domain])
    # out_name 为空时沿用域名（常规用法）；微调权重制图时传
    # 如 "yunlong_fewshot_n5"，避免覆盖已有的零样本制图结果
    tag = out_name or domain
    out_dir = os.path.join(run_dir, "map")
    tile_dir = os.path.join(out_dir, "_tiles")
    if not os.path.isdir(tile_dir):
        os.makedirs(tile_dir)

    model, _ = build_model(run_dir, device, weights=weights)

    # 标准化统计量必须与训练时那份完全一致。
    #
    # 优先级：
    #   1. <run_dir>/norm_stats.json  训练脚本随权重一起写出的那份
    #   2. 数据集目录下的 norm_stats.json
    #   3. DATA_DIR/norm_stats.json   兜底
    #
    # 不能反过来：data/dataset/aef/norm_stats.json 是早期 64×64 数据集
    # 算的（150 万像元），与当前 32×32 训练用的 84672 像元不同源，
    # 用它会让特征分布错位、制图结果不可信。
    st = None
    cand = os.path.join(run_dir, "norm_stats.json")
    if os.path.isfile(cand):
        st = cand
    else:
        cfg = json.load(open(os.path.join(run_dir, "config.json"),
                             encoding="utf-8"))
        aligned = cfg.get("args", {}).get("aligned_data")
        if aligned and os.path.isfile(aligned):
            cand = os.path.join(os.path.dirname(aligned), "norm_stats.json")
            if os.path.isfile(cand):
                st = cand
    if st is None:
        st = str(DATA_DIR / "norm_stats.json")

    _s = json.load(open(st, "r", encoding="utf-8"))
    log("标准化统计量 %s  n_pixels=%s"
        % (st, _s.get("n_valid_pixels")))
    mean = np.array(_s["mean"], dtype=np.float32)
    std = np.array(_s["std"], dtype=np.float32)

    with rasterio.open(tif) as src:
        H, W = src.height, src.width
        n_tiles = (H + rows_per_tile - 1) // rows_per_tile
        log("AEF %d x %d  共 %d 条带（每带 %d 行）"
            % (W, H, n_tiles, rows_per_tile))

        for t in range(n_tiles):
            r_start = t * rows_per_tile
            r_end = min(H, r_start + rows_per_tile)
            nrows = r_end - r_start
            tile_path = os.path.join(tile_dir, "%s_r%04d.npy" % (tag, t))

            if os.path.isfile(tile_path):
                log("  条带 %d/%d 已存在，跳过" % (t + 1, n_tiles))
                continue

            prob_acc = np.zeros((nrows, W), dtype=np.float32)
            cnt_acc = np.zeros((nrows, W), dtype=np.float32)

            # 该带内的滑窗起点（含 patch 高度，需要向下扩展读取范围）
            rs = list(range(r_start, max(r_start + 1, r_end - patch + 1), stride))
            if rs and rs[-1] + patch < r_end:
                rs.append(max(r_start, r_end - patch))
            cs = list(range(0, max(1, W - patch + 1), stride))
            if cs and cs[-1] != W - patch:
                cs.append(max(0, W - patch))

            buf_x, buf_rc = [], []
            done = 0
            total = len(rs) * len(cs)

            def flush():
                nonlocal done
                if not buf_x:
                    return
                xb = torch.from_numpy(np.stack(buf_x).astype(np.float32)).to(device)
                with torch.no_grad():
                    out = model(xb)
                    pr = F.softmax(out, dim=1)[:, 1].cpu().numpy()
                for k, (rr, cc) in enumerate(buf_rc):
                    # 只累加落在本条带内的行
                    rr0 = max(rr, r_start)
                    rr1 = min(rr + patch, r_end)
                    if rr1 <= rr0:
                        continue
                    src0 = rr0 - rr
                    src1 = src0 + (rr1 - rr0)
                    prob_acc[rr0 - r_start:rr1 - r_start, cc:cc + patch] += \
                        pr[k][src0:src1]
                    cnt_acc[rr0 - r_start:rr1 - r_start, cc:cc + patch] += 1.0
                done += len(buf_x)
                buf_x.clear()
                buf_rc.clear()

            for r in rs:
                for c in cs:
                    h = min(patch, H - r)
                    w = min(patch, W - c)
                    if h <= 0 or w <= 0:
                        continue
                    raw = src.read(window=Window(c, r, w, h))
                    if raw.shape[1] != patch or raw.shape[2] != patch:
                        buf = np.full((raw.shape[0], patch, patch), -128,
                                      dtype=raw.dtype)
                        buf[:, :raw.shape[1], :raw.shape[2]] = raw
                        raw = buf
                    valid = ~(raw == -128).any(axis=0)
                    q = raw.astype(np.float32)
                    dec = np.sign(q) * (q / np.float32(127.5)) ** 2
                    dec[:, ~valid] = 0.0
                    arr = (np.moveaxis(dec, 0, -1) - mean) / std
                    buf_x.append(np.transpose(arr, (2, 0, 1)))
                    buf_rc.append((r, c))
                    if len(buf_x) >= batch:
                        flush()
            flush()

            prob = np.divide(prob_acc, np.maximum(cnt_acc, 1.0),
                             out=np.zeros_like(prob_acc), where=cnt_acc > 0)
            prob[cnt_acc <= 0] = -1.0          # 无有效输入的标记
            np.save(tile_path, prob.astype(np.float16))
            log("  条带 %d/%d 完成（滑窗 %d 个，有效 %.1f%%）"
                % (t + 1, n_tiles, total,
                   float((cnt_acc > 0).mean()) * 100))


def merge_tiles(run_dir, domain, threshold, rows_per_tile, out_name=None):
    import rasterio

    tif = os.path.abspath(AEF_TIF[domain])
    # out_name 为空时沿用域名（常规用法）；微调权重制图时传
    # 如 "yunlong_fewshot_n5"，避免覆盖已有的零样本制图结果
    tag = out_name or domain
    out_dir = os.path.join(run_dir, "map")
    tile_dir = os.path.join(out_dir, "_tiles")

    with rasterio.open(tif) as src:
        H, W = src.height, src.width
        crs, transform = src.crs, src.transform

    n_tiles = (H + rows_per_tile - 1) // rows_per_tile
    missing = [t for t in range(n_tiles)
               if not os.path.isfile(os.path.join(tile_dir,
                                                  "%s_r%04d.npy" % (tag, t)))]
    if missing:
        log("[未完成] 还缺 %d 个条带，例如 %s" % (len(missing), missing[:5]))
        return None

    prob = np.zeros((H, W), dtype=np.float32)
    for t in range(n_tiles):
        p = os.path.join(tile_dir, "%s_r%04d.npy" % (tag, t))
        arr = np.load(p).astype(np.float32)
        r0 = t * rows_per_tile
        r1 = min(H, r0 + rows_per_tile)
        prob[r0:r1] = arr

    nodata = prob < 0
    prob[nodata] = 0.0

    binary = np.zeros((H, W), dtype=np.uint8)
    binary[prob >= threshold] = 1
    binary[nodata] = 255

    prob_out = prob.copy()
    prob_out[nodata] = -9999.0

    base = {"driver": "GTiff", "height": H, "width": W, "count": 1,
            "crs": crs, "transform": transform, "compress": "deflate",
            "tiled": True, "blockxsize": 256, "blockysize": 256,
            "BIGTIFF": "IF_SAFER"}

    bin_path = os.path.join(out_dir, "%s_binary.tif" % tag)
    with rasterio.open(bin_path, "w", dtype="uint8", nodata=255,
                       **base) as dst:
        dst.write(binary, 1)

    prob_path = os.path.join(out_dir, "%s_prob.tif" % tag)
    with rasterio.open(prob_path, "w", dtype="float32", nodata=-9999.0,
                       **base) as dst:
        dst.write(prob_out, 1)

    n_bld = int((binary == 1).sum())
    n_valid = int((~nodata).sum())
    log("二值图 %s" % bin_path)
    log("概率图 %s" % prob_path)
    log("建筑像元 %d / 有效 %d = %.2f%%  面积约 %.2f km²"
        % (n_bld, n_valid, n_bld / max(1, n_valid) * 100, n_bld * 100 / 1e6))
    return bin_path


def make_preview(run_dir, domain, out_name=None):
    tag = out_name or domain
    import rasterio
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    p = os.path.join(run_dir, "map", "%s_binary.tif" % tag)
    if not os.path.isfile(p):
        return
    with rasterio.open(p) as ds:
        step = max(1, max(ds.height, ds.width) // 1400)
        b = ds.read(1)[::step, ::step]
    fig, ax = plt.subplots(figsize=(9, 13), dpi=110)
    ax.imshow(np.where(b == 255, 0.5, b), cmap="gray", vmin=0, vmax=1)
    ax.set_title("%s  building (white=1, gray=nodata)" % tag)
    ax.axis("off")
    fig.tight_layout()
    out = os.path.join(run_dir, "map", "%s_preview.png" % tag)
    fig.savefig(out)
    plt.close(fig)
    log("预览 %s" % out)


def main():
    ap = argparse.ArgumentParser(description="分块推理（支持续跑）")
    ap.add_argument("--run", default="v12")
    ap.add_argument("--domain", default="wuhua")
    ap.add_argument("--patch", type=int, default=32)
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--rows", type=int, default=512, help="每条带行数")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--weights", default=None,
                    help="权重文件路径；缺省用 outputs/<run>/best.pth。"
                         "微调权重在 outputs/<run>/fewshot/n<N>_<tag>/best.pth")
    ap.add_argument("--out-name", default=None,
                    help="输出文件名前缀；缺省等于域名。"
                         "指定后可避免覆盖已有制图，如 yunlong_fewshot_n5")
    args = ap.parse_args()

    run_dir = os.path.join(HERE, "outputs", args.run)
    if not os.path.isdir(run_dir):
        raise SystemExit("找不到 %s" % run_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("设备 %s" % device)

    weights = args.weights
    if weights:
        weights = os.path.abspath(weights)
        if not os.path.isfile(weights):
            raise SystemExit("找不到权重文件 " + weights)

    if not args.merge_only:
        run_tiles(run_dir, args.domain, device, args.patch, args.stride,
                  args.batch, args.rows, weights=weights,
                  out_name=args.out_name)

    p = merge_tiles(run_dir, args.domain, args.threshold, args.rows,
                    out_name=args.out_name)
    if p:
        make_preview(run_dir, args.domain, out_name=args.out_name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
