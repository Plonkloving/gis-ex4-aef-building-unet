#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AEF 特征与二分类结果的对比图

展示布局（每个案例一行，四栏）
    ① AEF 嵌入伪彩   A00/A01/A02 三通道拉伸到 0-1
                     说明：AEF 没有 RGB，只能用前三个嵌入维做伪彩，
                     颜色本身不表示地物真色，只用于观察空间纹理差异
    ② 人工真值       GT，黑=非建筑 白=建筑 灰=忽略
    ③ 模型概率       0-1 连续值，magma 色带
    ④ 二分类结果     threshold 0.5 后的 0/1

为什么选这四个案例
    覆盖三种建筑密度与一种失败模式，便于说明模型的能力边界：
      · 密集厂区（建筑占比 >20%）：检验大屋面识别
      · 中等城区（3-10%）：检验常规街区
      · 稀疏边缘（<5%）：检验小目标
      · 失败案例（低 IoU）：暴露漏检或误检机制

用法
    python viz_compare.py --run v12_aligned
    python viz_compare.py --run v12_aligned --threshold 0.5

产物
    outputs/<run>/viz/compare_aef_vs_binary.png
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def log(msg):
    print(msg, flush=True)


def build_model(run_dir, device):
    from modeling.aef_unet import AEFUNet
    cfg = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))
    a, info = cfg["args"], cfg["data_info"]
    kw = {"in_channels": info.get("in_channels", 64),
          "n_classes": info.get("n_classes", 2),
          "proj_channels": a.get("proj_channels", 32),
          "base_channels": a.get("base_channels", 64),
          "input_dropout": a.get("input_dropout", 0.0),
          "block_dropout": a.get("block_dropout", 0.0),
          "depth": a.get("depth", 4)}
    m = AEFUNet(**kw).to(device)
    ck = torch.load(os.path.join(run_dir, "best.pth"),
                    map_location=device, weights_only=True)
    m.load_state_dict(ck.get("state_dict", ck))
    m.eval()
    return m, cfg, kw


def load_data(cfg, device=None):
    a = cfg["args"]
    p = a.get("aligned_data")
    if not p or not os.path.isfile(p):
        raise SystemExit("config 里没有有效 aligned_data 路径")
    d = np.load(p, allow_pickle=False)
    st = os.path.join(os.path.dirname(p), "norm_stats.json")
    if not os.path.isfile(st):
        st = r"E:\GIS理论方法作业\EX4\data\dataset\aef\norm_stats.json"
    s = json.load(open(st, encoding="utf-8"))
    mean = np.array(s["mean"], dtype=np.float32)
    std = np.array(s["std"], dtype=np.float32)
    return d, mean, std


def pick_cases(feat, label, block, ids, val_blocks):
    """
    从验证块里挑 4 个案例：
      1) 建筑占比最高的窗（密集）
      2) 占比中等偏高的窗
      3) 占比最低但非零的窗
    再从这几个窗里各取「建筑像元最多」的 patch，保证内容可见。
    """
    stats = []
    for b in val_blocks:
        m = block == b
        if not m.any():
            continue
        lb = label[m]
        v = int((lb != 255).sum())
        n = int((lb == 1).sum())
        stats.append((b, n / max(v, 1), str(ids[m][0])))

    if not stats:
        return []

    stats.sort(key=lambda t: -t[1])
    chosen_blocks = [stats[0][0]]

    # 中等
    if len(stats) > 1:
        mid = sorted(stats, key=lambda t: abs(t[1] - 0.08))[0][0]
        if mid not in chosen_blocks:
            chosen_blocks.append(mid)

    # 最稀疏
    sp = stats[-1][0]
    if sp not in chosen_blocks:
        chosen_blocks.append(sp)

    cases = []
    for b in chosen_blocks:
        cand = np.where(block == b)[0]
        if len(cand) == 0:
            continue
        best = max(cand, key=lambda i: int((label[i] == 1).sum()))
        cases.append(int(best))
    return cases


def rgb_from_aef(f, lo_pct=2, hi_pct=98):
    """用前三个嵌入维做伪彩，逐通道稳健拉伸。"""
    rgb = f[..., :3].astype(np.float32).copy()
    for c in range(3):
        lo, hi = np.percentile(rgb[..., c], [lo_pct, hi_pct])
        rgb[..., c] = (rgb[..., c] - lo) / max(hi - lo, 1e-6)
    return np.clip(rgb, 0, 1)


def main():
    ap = argparse.ArgumentParser(description="AEF 特征与二分类对比图")
    ap.add_argument("--run", default="v12_aligned",
                    choices=["final", "v6", "v11", "v12", "v12_aligned", "v13"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--n-cases", type=int, default=4)
    args = ap.parse_args()

    run_dir = os.path.join(HERE, "outputs", args.run)
    if not os.path.isdir(run_dir):
        raise SystemExit("找不到运行目录 " + run_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("设备 " + str(device))

    model, cfg, kw = build_model(run_dir, device)
    info = cfg["data_info"]
    log("模型 %s" % kw)

    d, mean, std = load_data(cfg)
    feat, label, block, ids = d["feat"], d["label"], d["block"], d["ids"]
    val_blocks = info.get("val_blocks") or cfg["args"].get("val_blocks") or []
    log("验证块 %s  总 patch %d" % (val_blocks, len(feat)))

    cases = pick_cases(feat, label, block, ids, val_blocks)[:args.n_cases]
    if not cases:
        raise SystemExit("未能选出案例")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("需要 matplotlib")

    n = len(cases)
    fig, axes = plt.subplots(n, 4, figsize=(15.5, 3.9 * n), dpi=120)
    if n == 1:
        axes = axes.reshape(1, -1)

    col_titles = ["AEF embedding (A00/A01/A02)",
                  "Reference label",
                  "Predicted probability",
                  "Binary result (t=%.2f)" % args.threshold]
    for c, t in enumerate(col_titles):
        axes[0, c].set_title(t, fontsize=10)

    for r, i in enumerate(cases):
        wid = str(ids[i])
        x = (feat[i] - mean) / std
        xt = torch.from_numpy(
            np.transpose(x, (2, 0, 1))[None].astype(np.float32)).to(device)

        with torch.no_grad():
            out = model(xt)
            prob = F.softmax(out, dim=1)[0, 1].cpu().numpy()
        pred = (prob >= args.threshold).astype(np.uint8)

        gt = label[i]
        valid = (gt != 255)
        tp = int(((pred == 1) & (gt == 1) & valid).sum())
        fp = int(((pred == 1) & (gt == 0) & valid).sum())
        fn = int(((pred == 0) & (gt == 1) & valid).sum())
        iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0

        # ① AEF 伪彩
        axes[r, 0].imshow(rgb_from_aef(feat[i]), interpolation="nearest")
        axes[r, 0].set_ylabel("%s\nIoU %.2f" % (wid, iou), fontsize=9)

        # ② 真值
        axes[r, 1].imshow(np.where(valid, gt, 0.5), cmap="gray",
                          vmin=0, vmax=1, interpolation="nearest")
        axes[r, 1].set_xlabel("bld %d px" % int((gt == 1).sum()), fontsize=8)

        # ③ 概率
        im = axes[r, 2].imshow(prob, cmap="magma", vmin=0, vmax=1,
                               interpolation="nearest")
        axes[r, 2].set_xlabel("max %.2f" % float(prob.max()), fontsize=8)

        # ④ 二值 + 误差着色：绿色=正确，红色=误检，蓝色=漏检
        vis = np.zeros((*pred.shape, 3), dtype=np.float32)
        vis[..., 0] = ((pred == 1) & (gt == 0) & valid)   # FP 红
        vis[..., 2] = ((pred == 0) & (gt == 1) & valid)   # FN 蓝
        vis[..., 1] = (pred == 1) & (gt == 1) & valid     # TP 绿
        vis[valid & (pred == 0) & (gt == 0)] = 0.92       # TN 浅灰
        vis[~valid] = 0.45                                # 忽略 深灰
        axes[r, 3].imshow(vis, interpolation="nearest")
        axes[r, 3].set_xlabel("P %.2f  R %.2f" % (prec, rec), fontsize=8)

        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    # 图例说明
    from matplotlib.patches import Patch
    handles = [Patch(color=(0, 0.8, 0), label="TP correct"),
               Patch(color=(0.9, 0, 0), label="FP false alarm"),
               Patch(color=(0, 0, 0.9), label="FN missed"),
               Patch(color=(0.92, 0.92, 0.92), label="TN background")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, 0.005))

    fig.suptitle("AEF embedding vs U-Net building classification  (%s, %s)"
                 % (args.run, info.get("domain", "wuhua")), fontsize=12)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))

    out_dir = os.path.join(run_dir, "viz")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    p = os.path.join(out_dir, "compare_aef_vs_binary.png")
    fig.savefig(p)
    plt.close(fig)

    log("对比图 " + p)
    for i in cases:
        log("  案例 %s" % str(ids[i]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
