#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""少样本微调后的双向评估：源域保持 vs 目标域增益

问题
    finetune_fewshot.py 只测了云龙 4 个评价窗，能看出微调在目标域
    做到什么程度，但看不出"为了这个收益，五华那边丢了多少"。
    没有源域的数字，就无法把 ΔIoU 拆成
        · 目标域增益（云龙从多少涨到多少）
        · 源域遗忘（五华从 0.3056 掉到多少）

本脚本做什么
    1. 载入 v12_aligned 的原始权重，测五华 val 与云龙 4 窗（基线）
    2. 在云龙 N 个窗上微调，再测同样两处
    3. 输出四格表 + ΔIoU 分解

口径
    五华：block 4/30/34，147 patch，全部有效像元汇总混淆矩阵。
          与 train_aef.py 的 val_iou 同口径（argmax == threshold 0.5），
          因此基线应能复现 config 里的 0.3056。
    云龙：4 个评价窗的中心 patch，与 finetune_fewshot.py 一致。

产物
    outputs/v12_aligned/fewshot/bidirectional_<tag>.json

用法
    python eval_bidirectional.py --sizes 5 --repeats 1 --tag n5
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import finetune_fewshot as ff

IGNORE = 255

WUHUA_NPZ = Path("E:/GIS理论方法作业/EX4/data/dataset/aef_v12_aligned/"
                 "wuhua_patches.npz")
WUHUA_VAL_BLOCKS = (4, 30, 34)


def log(msg):
    print(msg, flush=True)


def load_wuhua():
    if not WUHUA_NPZ.is_file():
        raise SystemExit("找不到五华数据集：" + str(WUHUA_NPZ))
    d = np.load(WUHUA_NPZ, allow_pickle=False)
    return (d["feat"], d["label"], d["valid"], d["block"],
            d["row"], d["col"])


def eval_wuhua(model, feat, label, valid, block, row, col, device,
               mean, std, blocks=WUHUA_VAL_BLOCKS, threshold=0.5, batch=32):
    """
    五华验证块上的 IoU，复刻训练脚本的 score_unique 口径。

    为什么不能逐 patch 汇总
        构建脚本对每个窗做了 7×7 位移增强，同一地理像元会在多个
        patch 里各出现一次。逐 patch 累加混淆矩阵会把同一像元
        重复计入 1–49 次，且各 patch 的可见区域不同，
        IoU 既被抬高又被加权不均。

        score_unique 的做法：按 (row+dy, col+dx) 把同一地理像元的
        概率取平均，再统一阈值化。这才是训练时记录 0.3056 的口径，
        也是本脚本必须复现的口径——否则基线对不上，
        "五华掉了多少"就没有意义。
    """
    from evaluate_aligned import score_unique

    model.eval()
    sel = np.flatnonzero(np.isin(block, list(blocks)))
    if len(sel) == 0:
        raise SystemExit("五华验证块在数据集中不存在")

    probs = []
    with torch.no_grad():
        for begin in range(0, len(sel), batch):
            take = sel[begin:begin + batch]
            x = (feat[take] - mean) / std
            x = np.transpose(x, (0, 3, 1, 2)).astype(np.float32)
            p = F.softmax(model(torch.from_numpy(x).to(device)),
                          dim=1)[:, 1].cpu().numpy()
            probs.append(p)

    m = score_unique(np.concatenate(probs), label[sel], valid[sel],
                     row[sel], col[sel], threshold=threshold)
    m["n_patches"] = int(len(sel))
    return m


def main():
    ap = argparse.ArgumentParser(description="微调后的源域/目标域双向评估")
    ap.add_argument("--sizes", type=int, nargs="+", default=[5])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tag", default="bidir")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("设备 " + str(device))

    # ---- 统计量：两个域共用五华训练期冻结的那份 ----
    with open(ff.RUN_DIR / "norm_stats.json", "r", encoding="utf-8") as f:
        s = json.load(f)
    mean = np.array(s["mean"], dtype=np.float32)
    std = np.array(s["std"], dtype=np.float32)

    # ---- 云龙 ----
    yf, yl, yv, yids, yrow, ycol = ff.load_yunlong()
    ycenter = ff.center_indices(yids, yl, required=ff.EVAL_WINDOWS)
    ff.check_source_consistency(yf, yrow, ycol, ycenter)

    # ---- 五华 ----
    wf, wl, wv, wblk, wrow, wcol = load_wuhua()
    log("五华 patch %d  验证块 %s" % (len(wf), list(WUHUA_VAL_BLOCKS)))

    # ---- 基线 ----
    base, kw, ck = ff.build_model(device)
    log("源模型 epoch %s  config val_iou %.4f"
        % (ck.get("epoch"), ck.get("val_iou") or 0))

    w0 = eval_wuhua(base, wf, wl, wv, wblk, wrow, wcol, device, mean, std,
                    threshold=args.threshold)
    y0 = ff.evaluate(base, yf, yl, yv, yids, ff.EVAL_WINDOWS, ycenter,
                     device, mean, std, args.threshold)
    log("基线  五华 val IoU %.4f  |  云龙 4 窗 IoU %.4f  Δ %.4f"
        % (w0["iou"], y0["iou"], w0["iou"] - y0["iou"]))

    rows = []

    for n_win in args.sizes:
        wins = ff.pick_finetune_windows(yids, yl, n_win, seed=42)
        sel = np.isin(yids, wins)
        lb = yl[sel]
        dens = float((lb == 1).sum()) / max(1, int((lb != IGNORE).sum()))
        log("-" * 64)
        log("微调 %d 窗  %d patch  建筑占比 %.2f%%"
            % (len(wins), int(sel.sum()), dens * 100))

        wl_list, yl_list = [], []
        for rep in range(args.repeats):
            m, _, _ = ff.build_model(device)
            m, _, _ = ff.finetune_once(
                m, yf, yl, yv, yids, wins, device, mean, std,
                args.epochs, args.lr, seed=1000 + rep)
            wr = eval_wuhua(m, wf, wl, wv, wblk, wrow, wcol, device,
                            mean, std, threshold=args.threshold)
            yr = ff.evaluate(m, yf, yl, yv, yids, ff.EVAL_WINDOWS, ycenter,
                             device, mean, std, args.threshold)
            wl_list.append(wr["iou"]); yl_list.append(yr["iou"])
            log("  重复 %d  五华 %.4f  |  云龙 %.4f  Δ %.4f"
                % (rep + 1, wr["iou"], yr["iou"], wr["iou"] - yr["iou"]))

        wi = float(np.nanmean(wl_list))
        yi = float(np.nanmean(yl_list))
        rows.append({
            "n_windows": len(wins), "n_patches": int(sel.sum()),
            "building_ratio": round(dens, 4),
            "wuhua_iou": round(wi, 4),
            "yunlong_iou": round(yi, 4),
            "delta_iou": round(wi - yi, 4),
            "wuhua_drop": round(w0["iou"] - wi, 4),
            "yunlong_gain": round(yi - y0["iou"], 4),
            "repeats": args.repeats,
            "std_wuhua": round(float(np.nanstd(wl_list)), 4),
            "std_yunlong": round(float(np.nanstd(yl_list)), 4),
        })

    report = {
        "source_run": "v12_aligned",
        "source_domain": "wuhua",
        "target_domain": "yunlong",
        "threshold": args.threshold,
        "finetune": {"epochs": args.epochs, "lr": args.lr,
                     "repeats": args.repeats,
                     "frozen": "input_proj + inc + down1..down4",
                     "trainable": "up1..up4 + outc"},
        "wuhua_eval": {"blocks": list(WUHUA_VAL_BLOCKS),
                       "protocol": "argmax(threshold 0.5), all valid px"},
        "yunlong_eval": {"windows": list(ff.EVAL_WINDOWS),
                         "protocol": "center patch per window"},
        "baseline": {
            "wuhua_iou": round(w0["iou"], 4),
            "yunlong_iou": round(y0["iou"], 4),
            "delta_iou": round(w0["iou"] - y0["iou"], 4),
        },
        "runs": rows,
    }

    OUT = ff.OUT_DIR
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / ("bidirectional_%s.json" % args.tag)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8")

    log("=" * 64)
    log("双向评估")
    log("=" * 64)
    log("  %4s  %6s  %7s  %8s  %8s  %8s  %8s"
        % ("窗", "patch", "密度", "五华IoU", "云龙IoU", "ΔIoU", "五华掉"))
    log("  %4d  %6d  %7s  %8.4f  %8.4f  %8.4f  %8s"
        % (0, 0, "-", w0["iou"], y0["iou"], w0["iou"] - y0["iou"], "-"))
    for r in rows:
        log("  %4d  %6d  %6.1f%%  %8.4f  %8.4f  %8.4f  %8.4f"
            % (r["n_windows"], r["n_patches"], r["building_ratio"] * 100,
               r["wuhua_iou"], r["yunlong_iou"], r["delta_iou"],
               r["wuhua_drop"]))
    log("-" * 64)
    log("产物 " + str(dest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
