#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 AEF 64 通道数据训练原 U-Net（不改动原始 train.py）

与原 train.py 的差异
    Unet(n_channels=3, n_classes=5)   ->  64 通道 / 2 类
    make_data_loader                  ->  aef_dataset.build_loaders
    SGD + 多项式退火                   ->  AdamW + 余弦退火
    CrossEntropy / Focal              ->  Dice + BCE（应对 8% 不平衡）
    无早停                             ->  patience=10

用法
    python train_aef.py
    python train_aef.py --epochs 80 --batch-size 8 --lr 1e-4
    python train_aef.py --run-name exp1
"""

import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from aef_dataset import build_loaders
from modeling.unet import Unet

IGNORE = 255
SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]+$")


def log(msg):
    print("[" + time.strftime("%H:%M:%S") + "] " + msg, flush=True)


class DiceBCELoss(nn.Module):
    """Dice + BCE 加权，只在 label != 255 的像元上计算。"""

    def __init__(self, dice_weight=0.5, bce_weight=0.5, pos_weight=None):
        super().__init__()
        self.dw = dice_weight
        self.bw = bce_weight
        pw = torch.tensor([float(pos_weight)], dtype=torch.float32) \
            if pos_weight else torch.tensor([1.0], dtype=torch.float32)
        self.register_buffer("pos_weight", pw)

    def forward(self, logits, target):
        prob = F.softmax(logits, dim=1)[:, 1]
        valid = (target != IGNORE)
        if valid.sum() == 0:
            return logits.sum() * 0.0
        y = (target == 1).float()
        p = prob[valid]
        t = y[valid]
        inter = (p * t).sum()
        dice = (2 * inter + 1.0) / (p.sum() + t.sum() + 1.0)
        eps = 1e-6
        pc = p.clamp(eps, 1 - eps)
        w = self.pos_weight.to(pc.device)
        bce = -(w * t * pc.log() + (1 - t) * (1 - pc).log()).mean()
        return self.dw * (1.0 - dice) + self.bw * bce


def batch_counts(logits, target):
    pred = logits.argmax(dim=1)
    valid = (target != IGNORE)
    p = (pred == 1) & valid
    t = (target == 1) & valid
    return ((p & t).sum().item(), (p & ~t).sum().item(),
            (~p & t).sum().item(), (~p & ~t).sum().item())


def summarize(tp, fp, fn, tn):
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)
          if (prec == prec and rec == rec and prec + rec > 0) else float("nan"))
    return iou, prec, rec, f1


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train() if train else model.eval()
    total = 0.0
    tp = fp = fn_ = tn = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, desc="train" if train else "val", leave=False):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total += loss.item() * x.size(0)
            a, b, c, d = batch_counts(out, y)
            tp += a; fp += b; fn_ += c; tn += d
    n = max(1, len(loader.dataset))
    iou, prec, rec, f1 = summarize(tp, fp, fn_, tn)
    return {"loss": total / n, "iou": iou, "prec": prec, "rec": rec, "f1": f1}


def main():
    ap = argparse.ArgumentParser(description="AEF + U-Net 训练")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--dice-weight", type=float, default=0.5)
    ap.add_argument("--bce-weight", type=float, default=0.5)
    ap.add_argument("--pos-weight", type=float, default=None)
    ap.add_argument("--domain", default="wuhua")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("设备 " + str(device)
        + ("（" + torch.cuda.get_device_name(0) + "）"
           if device.type == "cuda" else ""))

    train_loader, val_loader, nclass, info = build_loaders(
        domain=args.domain, batch_size=args.batch_size,
        num_workers=args.workers, seed=args.seed)

    if args.pos_weight is None:
        r = info["building_ratio"]
        args.pos_weight = (1 - r) / max(r, 1e-6)
        log("自动正样本权重 %.2f（建筑占比 %.2f%%）" % (args.pos_weight, r * 100))

    model = Unet(n_channels=info["in_channels"], n_classes=nclass).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    log("Unet(in=%d, out=%d)  参数 %.2f M"
        % (info["in_channels"], nclass, nparam / 1e6))

    criterion = DiceBCELoss(args.dice_weight, args.bce_weight,
                            args.pos_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)

    if args.run_name:
        if not SAFE_NAME.match(args.run_name):
            raise SystemExit("--run-name 只允许字母数字下划线连字符")
        sub = args.run_name
    else:
        sub = "run_" + time.strftime("%Y%m%d_%H%M%S")

    out_dir = os.path.join(HERE, "outputs", sub)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    os.chdir(out_dir)

    with open("config.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "data_info": info,
                   "n_params": nparam, "device": str(device),
                   "torch": torch.__version__},
                  f, ensure_ascii=False, indent=2)

    with open("history.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "lr", "train_loss", "train_iou",
                                "val_loss", "val_iou", "val_prec",
                                "val_rec", "val_f1"])

    best = -1.0
    bad = 0

    log("=" * 62)
    log("开始训练  %d epoch  batch %d" % (args.epochs, args.batch_size))
    log("=" * 62)

    for ep in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, True)
        va = run_epoch(model, val_loader, criterion, optimizer, device, False)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        log("ep%03d train loss %.4f iou %.4f | val loss %.4f iou %.4f "
            "f1 %.4f prec %.4f rec %.4f"
            % (ep, tr["loss"], tr["iou"], va["loss"], va["iou"],
               va["f1"], va["prec"], va["rec"]))

        with open("history.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                ep, "%.8f" % lr_now,
                "%.6f" % tr["loss"], "%.6f" % tr["iou"],
                "%.6f" % va["loss"], "%.6f" % va["iou"],
                "%.6f" % va["prec"], "%.6f" % va["rec"],
                "%.6f" % va["f1"]])

        torch.save({"epoch": ep, "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_iou": va["iou"]}, "last.pth")

        cur = va["iou"]
        if cur == cur and cur > best:
            best = cur
            bad = 0
            torch.save({"epoch": ep, "state_dict": model.state_dict(),
                        "val_iou": cur, "info": info}, "best.pth")
            log("      ↑ 新的最优，val IoU %.4f" % cur)
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                log("      早停：连续 %d 轮无提升" % bad)
                break

    os.chdir(HERE)
    log("-" * 62)
    log("最优