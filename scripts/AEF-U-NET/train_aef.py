#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AEF-U-Net 训练脚本

数据    data/dataset/aef/<domain>_patches.npz（64 通道 AEF 嵌入 + 0/1 标签）
模型    modeling/aef_unet.py 的 AEFUNet
损失    Dice + BCE 加权（建筑仅 8.11%，纯 CE 会退化为全预测 0）

关键设置
    Dice + BCE        类别不平衡，Dice 直接优化重叠度
    正样本权重 11.3   (1-0.081)/0.081
    AdamW + 余弦退火  小样本 + 17M 参数，比 SGD 稳定
    梯度裁剪 5.0      防止梯度爆炸
    早停 patience=10  480 patch 容易过拟合
    按 block 划分     同窗滑出 patch 重叠 78%，随机切会泄漏

用法
    python train_aef.py
    python train_aef.py --epochs 80 --batch-size 4
    python train_aef.py --base-channels 32
    python train_aef.py --tag exp1
    python train_aef.py --smoke

产物
    outputs/ 下按运行名建立的子目录，内含：
    best.pth  last.pth  history.csv  config.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from aef_dataset import build_loaders
from modeling.aef_unet import AEFUNet

IGNORE = 255
SAFE_TAG = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def log(msg):
    print("[" + time.strftime("%H:%M:%S") + "] " + msg, flush=True)


class DiceBCELoss(nn.Module):
    """
    Dice + BCE 加权，只在 label != 255 的像元上计算。

    Dice 实现说明（关键）
        早期版本用把所有有效像元的概率求和作为分母：
            dice = 2*sum(p*t) / (sum(p) + sum(t))
        问题：有效像元里 92% 是非建筑。当模型输出 p≈0.5 时，
        sum(p) 被约 30000 个非建筑像元撑到 15000 量级，而 sum(t) 只有
        1300 左右。分母被非建筑主导，Dice 项几乎恒定，梯度信号极弱，
        模型退化为「全预测 0」——实测第 3 轮 val_rec 从 0.94 崩到 0.014。

        正确做法：按图（batch 内每个样本）分别算 Dice 再平均，
        分母只含该图的真实前景量。这样非建筑像元只通过 FP 影响分母，
        不会稀释信号。
    """

    def __init__(self, dice_weight=0.5, bce_weight=0.5, pos_weight=None):
        super().__init__()
        self.dw = dice_weight
        self.bw = bce_weight
        pw = torch.tensor([float(pos_weight)], dtype=torch.float32) \
            if pos_weight else torch.tensor([1.0], dtype=torch.float32)
        self.register_buffer("pos_weight", pw)

    def forward(self, logits, target):
        prob = F.softmax(logits, dim=1)[:, 1]          # [B,H,W]
        valid = (target != IGNORE)                     # [B,H,W]
        if valid.sum() == 0:
            return logits.sum() * 0.0

        y = (target == 1).float()

        # ---- Dice：逐图计算，再对有前景的图取平均 ----
        vm = valid.float()
        p = prob * vm
        t = y * vm
        dims = (1, 2)                                   # 每张图各自求和
        inter = (p * t).sum(dim=dims)
        denom = p.sum(dim=dims) + t.sum(dim=dims)
        dice_per = (2 * inter + 1.0) / (denom + 1.0)

        # 只统计真正含建筑或预测有建筑的图，避免全背景图稀释
        has_fg = (t.sum(dim=dims) > 0) | (p.sum(dim=dims) > 0)
        if has_fg.any():
            dice_loss = 1.0 - dice_per[has_fg].mean()
        else:
            dice_loss = 1.0 - dice_per.mean()

        # ---- BCE：逐像元 ----
        # 不加 pos_weight。Dice 项已负责不平衡，再给 BCE 加权会让
        # 正样本的正确预测也产生巨大 loss（pos_weight=3.4 时，
        # log(1-eps)≈-13.8 乘 3.4 得到 -47，完美预测的 loss 反而更高）。
        eps = 1e-6
        pc = prob.clamp(eps, 1 - eps)
        bce_map = -(y * pc.log() + (1 - y) * (1 - pc).log())
        bce = (bce_map * vm).sum() / vm.sum().clamp(min=1.0)

        return self.dw * dice_loss + self.bw * bce


def batch_counts(logits, target):
    pred = logits.argmax(dim=1)
    valid = (target != IGNORE)
    p = (pred == 1) & valid
    t = (target == 1) & valid
    return ((p & t).sum().item(), (p & ~t).sum().item(),
            (~p & t).sum().item(), (~p & ~t & valid).sum().item())


def summarize(tp, fp, fn, tn):
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)
          if (prec == prec and rec == rec and (prec + rec) > 0) else float("nan"))
    oa = (tp + tn) / max(1, tp + fp + fn + tn)
    return iou, prec, rec, f1, oa


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train() if train else model.eval()
    dataset = loader.dataset
    unique_eval = not train and dataset.grid is not None
    probabilities = []
    total = 0.0
    tp = fp = fn_ = tn = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            out = model(x)
            if unique_eval:
                probabilities.append(out.softmax(dim=1)[:, 1].cpu().numpy())
                continue
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total += loss.item() * x.size(0)
            a, b, c, d = batch_counts(out, y)
            tp += a; fp += b; fn_ += c; tn += d
    if unique_eval:
        from evaluate_aligned import score_unique

        idx = dataset.indices
        row, col = dataset.grid
        metrics = score_unique(np.concatenate(probabilities), dataset.label[idx],
                               dataset.valid[idx], row[idx], col[idx])
        metrics["prec"] = metrics["precision"]
        metrics["rec"] = metrics["recall"]
        return metrics

    n = max(1, len(dataset))
    iou, prec, rec, f1, oa = summarize(tp, fp, fn_, tn)
    return {"loss": total / n, "iou": iou, "prec": prec,
            "rec": rec, "f1": f1, "oa": oa}


def main():
    ap = argparse.ArgumentParser(description="AEF-U-Net 训练")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--stop-after", type=int,
                    help="固定实际训练轮数，学习率仍按 --epochs 调度")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-epochs", type=int, default=5,
                    help="学习率线性预热轮数，0 表示不预热")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--dice-weight", type=float, default=0.8,
                    help="Dice 权重，默认 0.8 让 Dice 主导，抑制全预测 0")
    ap.add_argument("--bce-weight", type=float, default=0.2)
    ap.add_argument("--pos-weight", type=float, default=None)
    ap.add_argument("--pos-weight-mode", default="sqrt",
                    choices=["sqrt", "full", "one"],
                    help="sqrt=sqrt(neg/pos) 平衡；full=neg/pos 保守；one=不加权")
    ap.add_argument("--base-channels", type=int, default=64)
    ap.add_argument("--proj-channels", type=int, default=32)
    ap.add_argument("--input-dropout", type=float, default=0.1)
    ap.add_argument("--block-dropout", type=float, default=0.0,
                    help="各 DoubleConv 内部 dropout，抗过拟合；建议 0.2–0.3")
    ap.add_argument("--depth", type=int, default=4, choices=[3, 4],
                    help="下采样层数：4 用于 64×64 patch，3 用于 32×32")
    ap.add_argument("--no-augment", action="store_true",
                    help="关闭几何增强")
    ap.add_argument("--no-stratified", action="store_true",
                    help="关闭分层验证集抽样，退回随机抽")
    ap.add_argument("--domain", default="wuhua")
    ap.add_argument("--aligned-data", help="含绝对行列坐标的对齐 NPZ")
    ap.add_argument("--val-blocks", type=int, nargs="+",
                    help="固定验证标注窗编号，其他窗用于训练")
    ap.add_argument("--val-window-ids", nargs="+", default=None,
                    help="按窗 ID 指定验证窗，如 wuhua:w19 yunlong:w10；"
                         "合并数据集里云龙块号带偏移，用此参数更直观")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.stop_after is not None and (args.smoke or not 1 <= args.stop_after <= args.epochs):
        ap.error("--stop-after 必须在 1 和 --epochs 之间，且不能与 --smoke 同用")
    if args.aligned_data is not None:
        args.aligned_data = os.path.abspath(args.aligned_data)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        log("设备 %s（%s）" % (device, torch.cuda.get_device_name(0)))
    else:
        log("设备 CPU（未检测到 CUDA）")

    train_loader, val_loader, nclass, info = build_loaders(
        domain=args.domain, batch_size=args.batch_size,
        num_workers=args.workers, seed=args.seed,
        augment=not args.no_augment,
        stratified=not args.no_stratified,
        crop_size=None, zero_ignore_input=args.aligned_data is None,
        aligned_data=args.aligned_data, fixed_val_blocks=args.val_blocks,
        val_window_ids=args.val_window_ids)

    if args.pos_weight is None:
        r = max(info["train_building_ratio"], 1e-6)
        neg_pos = (1 - r) / r
        mode = getattr(args, "pos_weight_mode", "sqrt")
        if mode == "sqrt":
            args.pos_weight = float(np.sqrt(neg_pos))
        elif mode == "full":
            args.pos_weight = float(neg_pos)
        else:
            args.pos_weight = 1.0
        log("正样本权重 %.2f（模式 %s，负正比 %.1f）"
            % (args.pos_weight, mode, neg_pos))

    model_kwargs = {
        "in_channels": info["in_channels"],
        "n_classes": nclass,
        "proj_channels": args.proj_channels,
        "base_channels": args.base_channels,
        "input_dropout": args.input_dropout,
        "block_dropout": args.block_dropout,
        "depth": args.depth,
    }
    model = AEFUNet(**model_kwargs).to(device)
    log(model.summary())

    criterion = DiceBCELoss(args.dice_weight, args.bce_weight,
                            args.pos_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    # 学习率调度：线性预热 + 余弦退火
    # 为什么不直接用余弦：17M 参数 + 480 样本，1e-4 起步会让模型在头几轮
    # 就跳进「全预测 0」的坏局部最优（v2 实测第 6 轮 val_rec 从 0.52 崩到 0.04）。
    # 预热让早期更新更保守，避免过早锁死到坏解。
    warmup = max(0, args.warmup_epochs)
    cosine_epochs = max(1, args.epochs - warmup)

    def lr_lambda(epoch: int) -> float:
        if warmup and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = (epoch - warmup) / float(cosine_epochs)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if args.tag is None:
        tag = "run_" + time.strftime("%Y%m%d_%H%M%S")
    else:
        if not SAFE_TAG.match(args.tag):
            raise SystemExit("--tag 只允许字母数字下划线连字符，长度 1-64")
        tag = args.tag

    # 输出到本脚本目录下的 outputs 子目录。
    # 不用 chdir：chdir 后写相对文件名无法静态确认是否越界，也会改变
    # 调用方的 cwd。改为显式拼出运行目录并校验其父目录正是 outputs；
    # tag 另受 SAFE_TAG 白名单约束（只允许字母数字下划线连字符）。
    outputs = os.path.join(HERE, "outputs")
    run_dir = os.path.join(outputs, tag)
    run_path = Path(run_dir).resolve()
    if run_path.parent != Path(outputs).resolve():
        raise SystemExit("训练目录越出 outputs")
    if not os.path.isdir(outputs):
        os.mkdir(outputs)
    if args.aligned_data is not None:
        if run_path.is_dir():
            raise SystemExit("运行目录已存在（重训不覆盖）")
        run_path.mkdir()
    elif not run_path.is_dir():
        run_path.mkdir()

    (run_path / "config.json").write_text(
        json.dumps({"args": vars(args), "data_info": info,
                    "n_params": model.n_params(), "device": str(device),
                    "torch": torch.__version__},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    if args.aligned_data is not None:
        dataset = train_loader.dataset
        (run_path / "norm_stats.json").write_text(
            json.dumps({"mean": dataset.mean.tolist(),
                        "std": dataset.std.tolist(),
                        "n_valid_pixels": info["norm_pixels"],
                        "train_blocks": info["train_blocks"]}, indent=2),
            encoding="utf-8")

    hist_path = run_path / "history.csv"
    hist_path.write_text(
        ",".join(["epoch", "lr", "train_loss", "train_iou",
                  "val_loss", "val_iou", "val_prec",
                  "val_rec", "val_f1", "val_oa",
                  "train_prec", "train_rec", "train_f1", "train_oa"]) + chr(10),
        encoding="utf-8")

    best = -1.0
    bad = 0
    best_state = None
    best_checkpoint = None
    fixed_epochs = args.stop_after is not None
    n_ep = 1 if args.smoke else (args.stop_after or args.epochs)

    log("=" * 62)
    log("训练 %d epoch  batch %d  lr %g" % (n_ep, args.batch_size, args.lr))
    log("=" * 62)

    for ep in range(1, n_ep + 1):
        # 让数据增强的随机模式随 epoch 变化；否则每轮都是同一套变换
        try:
            train_loader.dataset.set_epoch(ep)
        except AttributeError:
            pass

        tr = run_epoch(model, train_loader, criterion, optimizer, device, True)
        va = run_epoch(model, val_loader, criterion, optimizer, device, False)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        log("ep%03d | train loss %.4f iou %.4f | val loss %.4f iou %.4f "
            "f1 %.4f prec %.4f rec %.4f oa %.4f"
            % (ep, tr["loss"], tr["iou"], va["loss"], va["iou"],
               va["f1"], va["prec"], va["rec"], va["oa"]))

        with open(hist_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                ep, "%.8f" % lr_now,
                "%.6f" % tr["loss"], "%.6f" % tr["iou"],
                "%.6f" % va["loss"], "%.6f" % va["iou"],
                "%.6f" % va["prec"], "%.6f" % va["rec"],
                "%.6f" % va["f1"], "%.6f" % va["oa"],
                "%.6f" % tr["prec"], "%.6f" % tr["rec"],
                "%.6f" % tr["f1"], "%.6f" % tr["oa"]])

        if not fixed_epochs or ep == n_ep:
            torch.save({"epoch": ep, "state_dict": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "val_iou": va["iou"],
                        "model_kwargs": model_kwargs}, run_path / "last.pth")

        cur = va["iou"]
        if cur == cur and cur > best:
            best = cur
            bad = 0
            # 内存中留一份最优权重快照，用于崩溃回滚（不读写文件）
            if args.aligned_data is None:
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            checkpoint = {"epoch": ep, "state_dict": model.state_dict(),
                          "val_iou": cur, "info": info, "model_kwargs": model_kwargs}
            if fixed_epochs:
                # 固定预算任务在结束时写出权重，避免覆盖仍被占用的文件。
                checkpoint["state_dict"] = {
                    k: v.detach().to("cpu", copy=True) for k, v in checkpoint["state_dict"].items()
                }
                best_checkpoint = checkpoint
            else:
                torch.save(checkpoint, run_path / "best.pth")
            log("      ↑ 最优 val IoU %.4f" % cur)
        else:
            bad += 1

            # 崩溃检测：验证 IoU 跌破历史最优的一半，说明模型已跌入
            # 「全预测 0」的坏局部最优（v2 实测 val_rec 从 0.52 崩到 0.04）。
            # 此时回滚到最优权重并把 lr 减半，给模型一次重新进入好区域的机会。
            if best_state is not None and best > 0.05 and cur == cur \
                    and cur < best * 0.5:
                model.load_state_dict(best_state)
                for g in optimizer.param_groups:
                    g["lr"] *= 0.5
                log("      [回滚] val IoU %.4f < 最优 %.4f 的一半，"
                    "恢复最优权重并降低 lr" % (cur, best))
                bad = 0

            if not fixed_epochs and args.patience and bad >= args.patience:
                log("      早停：连续 %d 轮无提升" % bad)
                break

    if best_checkpoint is not None:
        torch.save(best_checkpoint, run_path / "best.pth")
    log("-" * 62)
    log("最优 val IoU %.4f" % best)
    log("产物 outputs/" + tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
