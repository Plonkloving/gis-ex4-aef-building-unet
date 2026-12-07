#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""推理与可视化：验证集四联图 + 全区 GeoTIFF 制图

两种模式
    --mode viz    验证集四联图（影像 / 真值 / 预测 / 概率）
    --mode full   全区滑窗推理，输出带 CRS 的二值图与概率图

安全说明
    权重加载使用 torch.load(..., weights_only=True)，只反序列化张量，
    不执行任意 pickle 代码。模型结构参数从 config.json 读取，
    不依赖权重文件内嵌的字典。

为什么先做验证集可视化
    单看 IoU 无法判断问题性质：是漏检、误检，还是边界偏移？
    四联图能一眼看出。当前 recall 0.76 / precision 0.26
    说明模型误报较多，这一步直接暴露误报发生在哪些地物上。

全区推理的关键约束
    · 必须用冻结的 norm_stats.json（五华训练统计量），不能重算
    · 滑窗重叠区用概率累加后取平均，避免接缝
    · 输出与输入 AEF 完全同网格，不做任何重投影

用法
    python predict.py --run final --mode viz
    python predict.py --run final --mode full --domain wuhua
    python predict.py --run final --mode full --domain yunlong

产物
    outputs/<run>/viz/viz_<domain>.png
    outputs/<run>/map/<domain>_binary.tif
    outputs/<run>/map/<domain>_prob.tif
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

from aef_dataset import (DATA_DIR, load_arrays,  # noqa: E402
                        split_by_block_stratified)
from modeling.aef_unet import AEFUNet  # noqa: E402

AEF_TIF = {
    "wuhua": os.path.join(HERE, "..", "..", "data", "aef", "2024", "48N",
                          "aef_2024_wuhua_mosaic.tif"),
    "yunlong": os.path.join(HERE, "..", "..", "data", "aef", "2024", "50N",
                            "xjfj00v47wpupxe7y-0000000000-0000000000.tif"),
}


def log(msg):
    print("[" + time.strftime("%H:%M:%S") + "] " + msg, flush=True)


def build_model_from_config(run_dir):
    """从 config.json 读模型结构参数，构建空模型。"""
    cfg_path = os.path.join(run_dir, "config.json")
    if not os.path.isfile(cfg_path):
        raise SystemExit("缺少 config.json：%s" % cfg_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    a = cfg.get("args", {})
    info = cfg.get("data_info", {})
    kw = {
        "in_channels": info.get("in_channels", 64),
        "n_classes": info.get("n_classes", 2),
        "proj_channels": a.get("proj_channels", 32),
        "base_channels": a.get("base_channels", 64),
        "input_dropout": a.get("input_dropout", 0.0),
        "block_dropout": a.get("block_dropout", 0.0),
        "depth": a.get("depth", 4),
    }
    return AEFUNet(**kw), kw, cfg


def load_model(run_dir, device):
    """加载权重。weights_only=True 只允许张量，安全。"""
    model, kw, cfg = build_model_from_config(run_dir)
    ckpt = torch.load(os.path.join(run_dir, "best.pth"),
                      map_location=device, weights_only=True)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state)
    model.eval().to(device)
    meta = {"val_iou": ckpt.get("val_iou"), "epoch": ckpt.get("epoch"),
            "model_kwargs": kw, "config": cfg}
    return model, meta


def load_data_for_run(run_dir, cfg, domain):
    """
    按运行目录里 config.json 的记录加载对应数据集。

    为什么不能只用默认数据集
        不同运行可能训练在 aef/ 或 aef_v12_aligned/ 上，两者的
        patch 尺寸、样本数、验证块都不同。用错数据集会导致
        验证集不一致，指标无法对比。

    返回 (feat, label, block, ids, mean, std, val_blocks)
    """
    a = cfg.get("args", {})
    info = cfg.get("data_info", {})

    aligned = a.get("aligned_data")
    if aligned and os.path.isfile(aligned):
        npz = aligned
        stats_path = os.path.join(os.path.dirname(aligned), "norm_stats.json")
        if not os.path.isfile(stats_path):
            stats_path = os.path.join(DATA_DIR, "norm_stats.json")
        log("数据集 %s" % os.path.basename(npz))
    else:
        npz = str(DATA_DIR / ("%s_patches.npz" % domain))
        stats_path = str(DATA_DIR / "norm_stats.json")

    d = np.load(npz, allow_pickle=False)
    s = json.load(open(stats_path, "r", encoding="utf-8"))
    mean = np.array(s["mean"], dtype=np.float32)
    std = np.array(s["std"], dtype=np.float32)

    val_blocks = info.get("val_blocks") or a.get("val_blocks") or []
    return (d["feat"], d["label"], d["block"], d["ids"],
            mean, std, list(val_blocks))


# ============================================================
# 验证集四联图
# ============================================================

def run_viz(run_dir, domain, device, n_show=6):
    out_dir = os.path.join(run_dir, "viz")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    model, meta = load_model(run_dir, device)
    log("模型 %s" % meta["model_kwargs"])
    log("val_iou %s  epoch %s" % (meta["val_iou"], meta["epoch"]))

    feat, label, block, ids, mean, std, val_blocks = load_data_for_run(
        run_dir, meta["config"], domain)
    log("验证块 %s  总 patch %d" % (val_blocks, len(feat)))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("需要 matplotlib")

    picks = []
    for b in val_blocks:
        cand = [i for i in range(len(feat)) if block[i] == b]
        if cand:
            picks.append(max(cand, key=lambda i: int((label[i] == 1).sum())))
    if not picks:
        raise SystemExit("验证块无可用 patch")

    picks.sort(key=lambda i: -int((label[i] == 1).sum()))
    picks = picks[:n_show]
    if not picks:
        raise SystemExit("验证集无可用 patch")

    rows = len(picks)
    fig, axes = plt.subplots(rows, 4, figsize=(16, 3.8 * rows), dpi=110)
    if rows == 1:
        axes = axes.reshape(1, -1)

    tot = dict(tp=0, fp=0, fn=0, tn=0)

    for r, i in enumerate(picks):
        wid = str(ids[i])
        x = (feat[i] - mean) / std
        xt = torch.from_numpy(
            np.transpose(x, (2, 0, 1))[None].astype(np.float32)).to(device)

        with torch.no_grad():
            out = model(xt)
            prob = F.softmax(out, dim=1)[0, 1].cpu().numpy()

        pred = (prob >= 0.5).astype(np.uint8)
        gt = label[i]
        valid = (gt != 255)

        tp = int(((pred == 1) & (gt == 1) & valid).sum())
        fp = int(((pred == 1) & (gt == 0) & valid).sum())
        fn = int(((pred == 0) & (gt == 1) & valid).sum())
        tn = int(((pred == 0) & (gt == 0) & valid).sum())
        for k, v in zip(("tp", "fp", "fn", "tn"), (tp, fp, fn, tn)):
            tot[k] += v

        # AEF 无 RGB，用 A00-A02 做伪彩
        rgb = feat[i][..., :3].astype(np.float32).copy()
        for c in range(3):
            lo, hi = np.percentile(rgb[..., c], [2, 98])
            rgb[..., c] = (rgb[..., c] - lo) / max(hi - lo, 1e-6)
        rgb = np.clip(rgb, 0, 1)

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title("%s  AEF A00-A02" % wid, fontsize=9)

        axes[r, 1].imshow(np.where(valid, gt, 0.5), cmap="gray", vmin=0, vmax=1)
        axes[r, 1].set_title("GT  bld %d px" % int((gt == 1).sum()), fontsize=9)

        axes[r, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
        axes[r, 2].set_title("Pred  IoU %.3f" % iou, fontsize=9)

        axes[r, 3].imshow(prob, cmap="magma", vmin=0, vmax=1)
        axes[r, 3].set_title("Prob  max %.2f" % prob.max(), fontsize=9)

        for c in range(4):
            axes[r, c].axis("off")

    iou = tot["tp"] / max(1, tot["tp"] + tot["fp"] + tot["fn"])
    f1 = 2 * tot["tp"] / max(1, 2 * tot["tp"] + tot["fp"] + tot["fn"])
    fig.suptitle("%s  IoU %.4f  F1 %.4f  TP %d  FP %d  FN %d"
                 % (domain, iou, f1, tot["tp"], tot["fp"], tot["fn"]),
                 fontsize=12)
    fig.tight_layout()
    p = os.path.join(out_dir, "viz_%s.png" % domain)
    fig.savefig(p)
    plt.close(fig)
    log("四联图 %s" % p)
    log("IoU %.4f  F1 %.4f  TP %d  FP %d  FN %d"
        % (iou, f1, tot["tp"], tot["fp"], tot["fn"]))
    return p


# ============================================================
# 全区滑窗推理
# ============================================================

def run_full(run_dir, domain, device, patch=64, stride=32, batch=16,
             threshold=0.5):
    import rasterio
    from rasterio.windows import Window

    tif = os.path.abspath(AEF_TIF[domain])
    if not os.path.isfile(tif):
        raise SystemExit("找不到 AEF：%s" % tif)

    out_dir = os.path.join(run_dir, "map")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    model, meta = load_model(run_dir, device)
    log("模型 %s  val_iou %s" % (meta["model_kwargs"], meta["val_iou"]))

    _, _, _, _, mean, std, _ = load_data_for_run(run_dir, meta["config"], domain)
    log("冻结统计量 mean %.4f±%.4f  std %.4f±%.4f"
        % (mean.mean(), mean.std(), std.mean(), std.std()))

    with rasterio.open(tif) as src:
        H, W = src.height, src.width
        log("AEF %d x %d  CRS %s" % (W, H, src.crs))

        prob_sum = np.zeros((H, W), dtype=np.float32)
        cnt = np.zeros((H, W), dtype=np.float32)

        rows = list(range(0, max(1, H - patch + 1), stride))
        cols = list(range(0, max(1, W - patch + 1), stride))
        if rows and rows[-1] != H - patch:
            rows.append(max(0, H - patch))
        if cols and cols[-1] != W - patch:
            cols.append(max(0, W - patch))

        total = len(rows) * len(cols)
        log("滑窗 %d 个（patch=%d stride=%d）" % (total, patch, stride))

        buf_x, buf_rc = [], []
        done = 0

        def flush():
            nonlocal done
            if not buf_x:
                return
            xb = torch.from_numpy(np.stack(buf_x).astype(np.float32)).to(device)
            with torch.no_grad():
                out = model(xb)
                pr = F.softmax(out, dim=1)[:, 1].cpu().numpy()
            for k, (r0, c0) in enumerate(buf_rc):
                prob_sum[r0:r0 + patch, c0:c0 + patch] += pr[k]
                cnt[r0:r0 + patch, c0:c0 + patch] += 1.0
            done += len(buf_x)
            buf_x.clear()
            buf_rc.clear()
            if done % (batch * 50) == 0:
                log("  %d/%d (%.1f%%)" % (done, total, done / total * 100))

        for r in rows:
            for c in cols:
                raw = src.read(window=Window(c, r, patch, patch))
                if raw.shape[1] != patch or raw.shape[2] != patch:
                    continue
                valid = ~(raw == -128).any(axis=0)
                if not valid.any():
                    continue
                q = raw.astype(np.float32)
                dec = np.sign(q) * (q / np.float32(127.5)) ** 2
                dec[:, ~valid] = 0.0
                arr = np.moveaxis(dec, 0, -1)
                arr = (arr - mean) / std
                buf_x.append(np.transpose(arr, (2, 0, 1)))
                buf_rc.append((r, c))
                if len(buf_x) >= batch:
                    flush()
        flush()

        prob = np.divide(prob_sum, np.maximum(cnt, 1.0),
                         out=np.zeros_like(prob_sum), where=cnt > 0)
        nodata_mask = cnt <= 0

        binary = np.zeros((H, W), dtype=np.uint8)
        binary[prob >= threshold] = 1
        binary[nodata_mask] = 255

        prob_out = prob.copy()
        prob_out[nodata_mask] = -9999.0

        base = {"driver": "GTiff", "height": H, "width": W, "count": 1,
                "crs": src.crs, "transform": src.transform,
                "compress": "deflate", "tiled": True,
                "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER"}

        bin_path = os.path.join(out_dir, "%s_binary.tif" % domain)
        with rasterio.open(bin_path, "w", dtype="uint8", nodata=255,
                           **base) as dst:
            dst.write(binary, 1)

        prob_path = os.path.join(out_dir, "%s_prob.tif" % domain)
        with rasterio.open(prob_path, "w", dtype="float32", nodata=-9999.0,
                           **base) as dst:
            dst.write(prob_out, 1)

        n_bld = int((binary == 1).sum())
        n_valid = int((~nodata_mask).sum())
        log("二值图 %s" % bin_path)
        log("概率图 %s" % prob_path)
        log("建筑像元 %d / 有效 %d = %.2f%%  面积约 %.2f km²"
            % (n_bld, n_valid, n_bld / max(1, n_valid) * 100,
               n_bld * 100.0 / 1e6))

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            step = max(1, max(H, W) // 1200)
            fig, ax = plt.subplots(1, 2, figsize=(14, 7), dpi=100)
            ax[0].imshow(binary[::step, ::step], cmap="gray", vmin=0, vmax=1)
            ax[0].set_title("%s binary (t=%.2f)" % (domain, threshold))
            ax[0].axis("off")
            pshow = prob[::step, ::step].copy()
            pshow[nodata_mask[::step, ::step]] = np.nan
            im = ax[1].imshow(pshow, cmap="magma", vmin=0, vmax=1)
            ax[1].set_title("%s probability" % domain)
            ax[1].axis("off")
            fig.colorbar(im, ax=ax[1], fraction=0.04)
            fig.tight_layout()
            prev = os.path.join(out_dir, "%s_preview.png" % domain)
            fig.savefig(prev)
            plt.close(fig)
            log("预览 %s" % prev)
        except Exception as e:
            log("预览失败：%s" % e)

    return bin_path


# ============================================================

def main():
    ap = argparse.ArgumentParser(description="AEF-U-Net 推理与制图")
    ap.add_argument("--run", default="final")
    ap.add_argument("--mode", default="viz", choices=["viz", "full"])
    ap.add_argument("--domain", default="wuhua")
    ap.add_argument("--patch", type=int, default=64)
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--n-show", type=int, default=6)
    args = ap.parse_args()

    run_dir = os.path.join(HERE, "outputs", args.run)
    if not os.path.isdir(run_dir):
        raise SystemExit("找不到运行目录：%s" % run_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("设备 %s" % device)

    if args.mode == "viz":
        run_viz(run_dir, args.domain, device, args.n_show)
    else:
        run_full(run_dir, args.domain, device, args.patch, args.stride,
                 args.batch, args.threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
