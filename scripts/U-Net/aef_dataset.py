#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AEF 数据适配器：把 480 个 patch 转成原 U-Net 代码可直接消费的格式

设计原则
    不改动 U-Net 目录里任何原始文件。原代码来自 milesial/Pytorch-UNet 教程，
    改动它会让"哪些是本实验的、哪些是原教程的"混在一起，难以交代。
    本脚本用适配器方式接入：

      · 继承 torch.utils.data.Dataset，产出 {"image", "label"} 字典
        （与原代码 train.py 中 sample['image'] / sample['label'] 完全对应）
      · image 形状 [64, 64, 64]，float32，已标准化
      · label 形状 [64, 64]，int64，取值 0/1/255
      · 按 block 分组划分训练/验证，防止相邻 patch 空间泄漏

数据来源
    data/dataset/aef/wuhua_patches.npz
        feat  [480, 64, 64, 64] float32
        label [480, 64, 64]     uint8
        block [480]             int32（空间块 ID = 窗口序号）
    data/dataset/aef/norm_stats.json

用法（在 U-Net 目录下）
    from aef_dataset import build_loaders
    train_loader, val_loader, nclass = build_loaders(batch_size=8)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


# 从 U-Net 目录向上两级找到 EX4 根
_UHERE = Path(__file__).resolve().parent
_EX4 = _UHERE.parents[1] if _UHERE.parent.name.lower() == "scripts" else _UHERE.parent
DATA_DIR = _EX4 / "data" / "dataset" / "aef"


def log(msg: str) -> None:
    print(msg, flush=True)


class AEFPatchDataset(Dataset):
    """
    AEF patch 数据集。

    样本字典：
        image : torch.float32 [C, H, W]   C=64（AEF 通道），H=W=64
        label : torch.int64   [H, W]      0/1/255
        meta  : dict          窗 ID、块 ID

    注意 image 做 transpose 到 [C,H,W]，因为 PyTorch 卷积要求通道在前。
    """

    def __init__(self, feat: np.ndarray, label: np.ndarray,
                 block: np.ndarray, ids: np.ndarray,
                 mean: np.ndarray, std: np.ndarray,
                 indices: np.ndarray | None = None):
        self.feat = feat
        self.label = label
        self.block = block
        self.ids = ids
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.indices = (np.arange(len(feat)) if indices is None
                        else np.asarray(indices))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        j = int(self.indices[i])
        x = self.feat[j]                                   # [H,W,C]
        # 标准化：逐通道 (x - mean) / std
        x = (x - self.mean) / self.std
        x = np.transpose(x, (2, 0, 1))                     # [C,H,W]
        y = self.label[j].astype(np.int64)                 # [H,W]
        return {
            "image": torch.from_numpy(np.ascontiguousarray(x)),
            "label": torch.from_numpy(np.ascontiguousarray(y)),
            "meta": {"id": str(self.ids[j]), "block": int(self.block[j])},
        }


def load_arrays(domain: str = "wuhua"):
    npz = DATA_DIR / f"{domain}_patches.npz"
    stats = DATA_DIR / "norm_stats.json"
    if not npz.exists():
        raise SystemExit(f"缺少 {npz}\n  请先运行 07_rebuild_dataset.py")
    if not stats.exists():
        raise SystemExit(f"缺少 {stats}")

    d = np.load(npz, allow_pickle=False)
    s = json.loads(stats.read_text(encoding="utf-8"))
    mean = np.array(s["mean"], dtype=np.float32)
    std = np.array(s["std"], dtype=np.float32)

    return (d["feat"], d["label"], d["block"], d["ids"], mean, std)


def split_by_block(block: np.ndarray, val_fraction: float = 0.2,
                   seed: int = 42):
    """
    按空间块划分训练/验证集。

    为什么必须按块而非随机切 patch：同一窗口滑出的 16 个 patch 高度重叠，
    若随机划分，训练集和验证集会共享几乎相同的像素，验证精度虚高。
    """
    blocks = np.unique(block)
    rng = np.random.default_rng(seed)
    rng.shuffle(blocks)

    n_val = max(1, int(round(len(blocks) * val_fraction)))
    val_blocks = set(blocks[:n_val].tolist())

    train_idx = np.where([b not in val_blocks for b in block])[0]
    val_idx = np.where([b in val_blocks for b in block])[0]
    return train_idx, val_idx, sorted(val_blocks)


def build_loaders(domain: str = "wuhua", batch_size: int = 8,
                  val_fraction: float = 0.2, num_workers: int = 0,
                  seed: int = 42):
    """返回 (train_loader, val_loader, n_classes, info)。"""
    feat, label, block, ids, mean, std = load_arrays(domain)

    # feat 形状 [N,H,W,C]，label 形状 [N,H,W]，比较空间两维
    if feat.shape[1:3] != label.shape[1:3]:
        raise SystemExit(
            f"特征与标签空间尺寸不匹配：{feat.shape[1:3]} vs {label.shape[1:3]}")

    train_idx, val_idx, val_blocks = split_by_block(block, val_fraction, seed)

    train_ds = AEFPatchDataset(feat, label, block, ids, mean, std, train_idx)
    val_ds = AEFPatchDataset(feat, label, block, ids, mean, std, val_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)

    # 二分类：0 非建筑，1 建筑
    n_classes = 2

    info = {
        "domain": domain,
        "n_total": int(len(feat)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "val_blocks": val_blocks,
        "in_channels": int(feat.shape[-1]),
        "patch": int(feat.shape[1]),
        "n_classes": n_classes,
    }

    valid_px = int((label != 255).sum())
    bld_px = int((label == 1).sum())
    info["building_ratio"] = round(bld_px / valid_px, 4) if valid_px else 0.0

    log(f"[AEF] {domain}  总 {info['n_total']} patch  "
        f"训练 {info['n_train']} / 验证 {info['n_val']}")
    log(f"      通道 {info['in_channels']}  尺寸 {info['patch']}  "
        f"建筑占比 {info['building_ratio']*100:.2f}%")
    log(f"      验证块 {val_blocks}")

    return train_loader, val_loader, n_classes, info


# ============================================================
# 自检
# ============================================================

if __name__ == "__main__":
    tr, va, nc, info = build_loaders(batch_size=4)
    batch = next(iter(tr))
    print()
    print("=== 批次自检 ===")
    print("image", tuple(batch["image"].shape), batch["image"].dtype)
    print("label", tuple(batch["label"].shape), batch["label"].dtype)
    print("label 取值", torch.unique(batch["label"]).tolist())
    print("image 范围 [%.3f, %.3f]" % (batch["image"].min(), batch["image"].max()))
    print("meta 示例", batch["meta"]["id"][0], batch["meta"]["block"][0])
    print()
    print("可直接用于原 U-Net：")
    print("  model = Unet(n_channels=%d, n_classes=%d)" % (info["in_channels"], nc))
    print("  out = model(batch['image'])   ->", )
    # 实际跑一次前向，确认通道数与尺寸都通
    import sys
    sys.path.insert(0, str(_UHERE))
    from modeling.unet import Unet
    m = Unet(n_channels=info["in_channels"], n_classes=nc)
    with torch.no_grad():
        out = m(batch["image"])
    print("输出 shape", tuple(out.shape), "（应为 [B, 2, 64, 64]）")
