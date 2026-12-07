"""AEF patch 数据集加载器

把 data/dataset/aef/<domain>_patches.npz 包装成 PyTorch Dataset，
产出原 U-Net 训练循环可直接消费的 {"image", "label"} 字典。

数据契约
    npz 内：
        feat  [N, H, W, C]  float32   C = 64（AEF A00–A63）
        label [N, H, W]     uint8     0 非建筑 / 1 建筑 / 255 忽略
        block [N]           int32     空间块 ID（=标注窗口序号）
        ids   [N]           str       窗口 ID

    Dataset 输出：
        image : float32 [C, H, W]  已按冻结统计量标准化
        label : int64   [H, W]
        meta  : dict    id / block

为什么按 block 划分训练/验证
    同一窗口按 stride=8 滑出 16 个 64×64 patch，彼此重叠 78%。
    若随机切分，验证集与训练集共享几乎相同的像素，验证 IoU 会虚高。
    按窗口分组后，验证窗口与训练窗口在地理上不相邻，才反映真实泛化。

为什么还要分层
    单纯随机抽 20% 的块会抽到大量「几乎无建筑」的窗（实测有 6 个窗建筑
    占比 0–1%）。这些窗上模型全预测 0 就有 99% 准确率，IoU 恒为 0，
    验证指标失去意义且不会随训练改善——表现为「十几轮就早停」。
    因此按建筑占比分三档（密集/中等/稀疏）分层抽样，保证验证集反映
    真实分布。

数据增强
    AEF 嵌入对翻转与 90° 旋转具有等变性（地物旋转后嵌入空间的关系不变），
    因此这些增强是安全的。不做颜色抖动——AEF 通道不是光谱反射率，
    亮度扰动会破坏嵌入语义。

标准化
    对齐数据先划分训练和验证，再用训练区的唯一有效像元拟合 mean / std。
    历史推理入口 load_arrays 仍读取对应旧权重的 norm_stats.json。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# 本文件在 scripts/AEF-U-NET/ 下，数据在 ../../data/dataset/aef
_HERE = Path(__file__).resolve().parent
_EX4 = _HERE.parents[1]
DATA_DIR = _EX4 / "data" / "dataset" / "aef"

# 分层阈值（建筑像元占比）
TIER_DENSE = 0.20      # >=20% 视为密集
TIER_MEDIUM = 0.02     # 2%–20% 视为中等，<2% 为稀疏


def log(msg: str) -> None:
    print(msg, flush=True)


class AEFPatchDataset(Dataset):
    """AEF 嵌入 patch 数据集，支持训练期几何增强。"""

    def __init__(self, feat, label, block, ids, mean, std,
                 indices=None, augment: bool = False, seed: int = 42,
                 crop_size: int | None = 32,
                 zero_ignore_input: bool = True, valid=None, grid=None):
        self.feat = feat
        self.label = label
        self.block = block
        self.ids = ids
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.indices = (np.arange(len(feat)) if indices is None
                        else np.asarray(indices, dtype=np.int64))
        self.augment = augment
        self.seed = seed
        # 训练期随机裁切的目标边长；None 或 >= patch 尺寸则关闭
        self.crop_size = crop_size
        # 是否把 255 区域的输入特征置零
        self.zero_ignore_input = zero_ignore_input
        self.valid = valid
        self.grid = grid
        self._epoch = 0

    def __len__(self) -> int:
        return int(len(self.indices))

    def set_epoch(self, epoch: int) -> None:
        """训练循环每轮调用，使增强模式随 epoch 变化。"""
        self._epoch = int(epoch)

    def _augment(self, x: np.ndarray, y: np.ndarray, i: int):
        """
        几何增强：随机翻转 + 随机 90° 旋转（x、y 同步变换）。

        输入输出均为 [H,W,C] 与 [H,W]。

        注意：这里只做「等变性安全」的变换。AEF 嵌入对旋转与镜像等变，
        地物在嵌入空间的关系不随朝向改变，因此这些增强不会引入错误标签。
        不做颜色抖动——AEF 通道不是光谱反射率，亮度扰动会破坏嵌入语义。
        """
        rng = np.random.default_rng(self.seed * 100003 + self._epoch * 9176 + i)

        if rng.random() < 0.5:
            x = x[:, ::-1, :]
            y = y[:, ::-1]
        if rng.random() < 0.5:
            x = x[::-1, :, :]
            y = y[::-1, :]

        k = int(rng.integers(0, 4))
        if k:
            x = np.rot90(x, k=k, axes=(0, 1))
            y = np.rot90(y, k=k, axes=(0, 1))

        return np.ascontiguousarray(x), np.ascontiguousarray(y)

    def _random_crop(self, x: np.ndarray, y: np.ndarray, i: int,
                     out_size: int | None = None):
        """
        从 patch 中随机裁出 out_size×out_size 子块（含标签区）。

        为什么要随机裁
            实测发现模型学到的不是建筑轮廓，而是「中心 32×32 方形区
            = 建筑倾向区」这个数据构造痕迹。四联图里预测结果是与
            标签区边界完全吻合的整齐方块，GT 只有 6 px 时也预测整块。

            原因是每个 patch 的标签区永远在正中、外围永远 255，
            模型只要记住位置就能拿到不错的 Dice，无需看特征。

            随机裁切让标签区在 patch 中的位置每轮都变，
            位置不再是稳定线索，模型被迫依赖 AEF 特征本身。

        实现
            只从「标签区完整落在裁剪窗内」的位置中随机选，
            避免裁出半截标签造成监督信号错误。
        """
        h, w = y.shape
        if out_size is None or out_size >= min(h, w):
            return x, y

        out_size = int(out_size)

        # 找标签区（!=255）的包围盒
        ys, xs = np.where(y != 255)
        if len(ys) == 0:
            return x, y
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())

        # 裁剪窗左上角必须满足：覆盖标签区，且不出界
        rmin = max(0, y1 - out_size + 1)
        rmax = min(y0, h - out_size)
        cmin = max(0, x1 - out_size + 1)
        cmax = min(x0, w - out_size)

        # 标签区比裁剪窗还大时无法完整覆盖，退化为居中裁切。
        # 这种情况必须仍输出固定尺寸，否则 batch 内张量形状不一致会报错。
        if rmax < rmin or cmax < cmin:
            r = (h - out_size) // 2
            c = (w - out_size) // 2
            return (x[r:r + out_size, c:c + out_size],
                    y[r:r + out_size, c:c + out_size])

        rng = np.random.default_rng(self.seed * 7919 + self._epoch * 104729 + i)
        r = int(rng.integers(rmin, rmax + 1))
        c = int(rng.integers(cmin, cmax + 1))

        return (x[r:r + out_size, c:c + out_size],
                y[r:r + out_size, c:c + out_size])

    def __getitem__(self, i: int) -> dict:
        j = int(self.indices[i])
        x = self.feat[j]                              # [H,W,C]
        y = self.label[j].astype(np.uint8)            # [H,W]

        if self.valid is not None:
            valid = self.valid[j]
            x = np.where(valid[..., None], (x - self.mean) / self.std, 0.0)
            y = np.where(valid, y, 255)

        # 随机裁切与几何增强解耦：裁切用于切断位置捷径，
        # 即使关闭几何增强也应生效
        if self.crop_size:
            x, y = self._random_crop(x, y, i, self.crop_size)

        if self.augment:
            x, y = self._augment(x, y, i)

        # 历史调用保留原输入处理。对齐数据以影像有效掩膜为准。
        if self.valid is None:
            if self.zero_ignore_input:
                x = np.where((y != 255)[..., None], x, 0.0)
            x = (x - self.mean) / self.std
        x = np.transpose(x, (2, 0, 1))                # [C,H,W]

        return {
            "image": torch.from_numpy(np.ascontiguousarray(x)),
            "label": torch.from_numpy(np.ascontiguousarray(y.astype(np.int64))),
            "meta": {"id": str(self.ids[j]),
                     "block": int(self.block[j])},
        }


def load_arrays(domain: str = "wuhua"):
    """读取 npz 与冻结统计量。"""
    npz = DATA_DIR / f"{domain}_patches.npz"
    stats = DATA_DIR / "norm_stats.json"
    if not npz.exists():
        raise SystemExit(f"缺少 {npz}\n  请先运行 scripts/local/07_rebuild_dataset.py")
    if not stats.exists():
        raise SystemExit(f"缺少 {stats}")

    d = np.load(npz, allow_pickle=False)
    s = json.loads(stats.read_text(encoding="utf-8"))
    mean = np.array(s["mean"], dtype=np.float32)
    std = np.array(s["std"], dtype=np.float32)
    if mean.shape[0] != d["feat"].shape[-1]:
        raise SystemExit(
            f"统计量通道数 {mean.shape[0]} 与特征通道数 "
            f"{d['feat'].shape[-1]} 不一致，请重新生成 norm_stats.json")
    return d["feat"], d["label"], d["block"], d["ids"], mean, std


def fit_aligned_stats(feat, valid, row, col, train_idx):
    """对训练输入覆盖的每个有效地理像元计一次。"""
    patch, y, x = np.nonzero(valid[train_idx])
    index = train_idx[patch]
    coords = ((row[index].astype(np.int64) + y) << 32) + col[index] + x
    _, first = np.unique(coords, return_index=True)
    pixels = feat[index[first], y[first], x[first]]
    mean = pixels.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = pixels.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std, len(pixels)


def block_stats(block: np.ndarray, label: np.ndarray):
    """统计每个块的建筑占比，返回 {block_id: ratio}。"""
    out = {}
    for b in np.unique(block):
        m = (block == b)
        lb = label[m]
        valid = int((lb != 255).sum())
        bld = int((lb == 1).sum())
        out[int(b)] = bld / valid if valid else 0.0
    return out


def split_by_block_stratified(label: np.ndarray, block: np.ndarray,
                              val_fraction: float = 0.2, seed: int = 42,
                              min_val_ratio: float = 0.005):
    """
    按建筑占比分层，从每层抽验证块；零建筑块一律留在训练集。

    为什么必须排除零建筑块
        实测 30 个块中有 5 个建筑占比为 0（裸土、梯田、林地）。
        抽进验证集后，模型在这些块上全预测 0 就有接近 100% 准确率，
        IoU 恒为 0，验证指标被稀释且不会随训练改善。
        v2 验证集 6 块中 w12 占比 0.00%、w15 0.49%、w48 0.59%，
        三块合计贡献的极少量正样本把整体 IoU 拖到 0.01 量级。

    分层规则
        密集 >=20%  /  中等 2%–20%  /  稀疏 <2% 但 >0
        零建筑块（恰为 0）不参与验证集抽样。

    返回 (train_idx, val_idx, val_blocks, tier_info)
    """
    ratios = block_stats(block, label)

    dense, medium, sparse, empty = [], [], [], []
    for b, r in ratios.items():
        if r <= 0.0:
            empty.append(b)
        elif r >= TIER_DENSE:
            dense.append(b)
        elif r >= TIER_MEDIUM:
            medium.append(b)
        else:
            sparse.append(b)

    tiers = [("dense", dense), ("medium", medium), ("sparse", sparse)]

    rng = np.random.default_rng(seed)
    val_blocks = []

    for name, pool in tiers:
        if not pool:
            continue
        pool = sorted(pool)
        rng.shuffle(pool)
        n_val = max(1, int(round(len(pool) * val_fraction)))
        # 至少给训练集留 1 块
        n_val = min(n_val, len(pool) - 1) if len(pool) > 1 else 0
        val_blocks.extend(pool[:n_val])

    # 过滤掉占比过低的验证块，避免验证指标被稀疏窗主导
    kept = [b for b in val_blocks if ratios.get(b, 0.0) >= min_val_ratio
            or ratios.get(b, 0.0) >= TIER_DENSE]
    if kept:
        val_blocks = kept

    val_set = set(val_blocks)
    train_idx = np.where([b not in val_set for b in block])[0]
    val_idx = np.where([b in val_set for b in block])[0]

    tier_info = {
        "dense_blocks": sorted(dense),
        "medium_blocks": sorted(medium),
        "sparse_blocks": sorted(sparse),
        "empty_blocks": sorted(empty),
        "val_blocks": sorted(val_blocks),
        "ratios": {str(k): round(v, 4) for k, v in sorted(ratios.items())},
    }
    return train_idx, val_idx, sorted(val_blocks), tier_info


def split_by_block(block: np.ndarray, val_fraction: float = 0.2,
                   seed: int = 42, label: np.ndarray | None = None):
    """
    兼容旧接口。若传入 label 则改用分层抽样，否则退化为纯随机。
    """
    if label is not None:
        tr, va, vb, _ = split_by_block_stratified(label, block,
                                                  val_fraction, seed)
        return tr, va, vb

    blocks = np.unique(block)
    rng = np.random.default_rng(seed)
    rng.shuffle(blocks)
    n_val = max(1, int(round(len(blocks) * val_fraction)))
    val_set = set(blocks[:n_val].tolist())
    train_idx = np.where([b not in val_set for b in block])[0]
    val_idx = np.where([b in val_set for b in block])[0]
    return train_idx, val_idx, sorted(val_set)


def blocks_from_window_ids(ids, block, wanted):
    """
    按窗 ID 反查块号。

    合并数据集里云龙的块号带偏移，直接传数字不直观。
    用窗 ID 指定验证窗，由本函数解析成实际块号。

    匹配规则（依次尝试，命中即止）：
      1. 完全相等
      2. 子串包含（"w19" 可命中 "wuhua_w19"）
      3. 去掉域名前缀后再比（"yunlong:w10" 与 "yunlong_w10" 视为同一个）

    返回 (块号列表, 未命中的 ID 列表)。
    """
    ids = np.asarray(ids).astype(str)
    block = np.asarray(block)

    def norm(s):
        # 统一分隔符并去掉重复的域名段：wuhua:wuhua_w19 -> wuhua_w19
        s = str(s).replace(":", "_")
        parts = s.split("_")
        if len(parts) >= 3 and parts[0] == parts[1]:
            s = "_".join(parts[1:])
        return s

    norm_ids = np.array([norm(x) for x in ids])
    found, missing = set(), []

    for w in wanted:
        wn = norm(w)
        hit = np.flatnonzero(ids == str(w))
        if hit.size == 0:
            hit = np.flatnonzero(norm_ids == wn)
        if hit.size == 0:
            hit = np.flatnonzero(np.char.find(ids, str(w)) >= 0)
        if hit.size == 0:
            hit = np.flatnonzero(np.char.find(norm_ids, wn) >= 0)
        if hit.size == 0:
            missing.append(w)
            continue
        found.update(np.unique(block[hit]).tolist())

    return sorted(found), missing


def build_loaders(domain: str = "wuhua", batch_size: int = 8,
                  val_fraction: float = 0.2, num_workers: int = 0,
                  seed: int = 42, augment: bool = True,
                  stratified: bool = True, crop_size: int | None = 32,
                  zero_ignore_input: bool = True, aligned_data=None,
                  fixed_val_blocks=None, val_window_ids=None):
    """
    返回 (train_loader, val_loader, n_classes, info)。

    augment           : 训练集是否做几何增强
    stratified        : 是否按建筑占比分层抽验证块
    crop_size         : 训练期随机裁切边长；None 表示不裁
    zero_ignore_input : 是否把 255 区域输入置零

    注意：验证集不做裁切、不做增强、不置零，
    保持与推理时完全一致的输入形态，否则验证指标与真实推理不符。
    """
    valid = grid = None
    if aligned_data is None:
        feat, label, block, ids, mean, std = load_arrays(domain)
    else:
        with np.load(aligned_data, allow_pickle=False) as data:
            feat, label, block, ids = (data[k] for k in ("feat", "label", "block", "ids"))
            valid = data["valid"]
            grid = data["row"], data["col"]

    if feat.shape[1:3] != label.shape[1:3]:
        raise SystemExit(
            f"特征与标签空间尺寸不匹配：{feat.shape[1:3]} vs {label.shape[1:3]}")

    # 用窗 ID 指定验证窗时，先解析成块号（合并数据集里块号带偏移）
    if val_window_ids:
        resolved, missing = blocks_from_window_ids(ids, block, val_window_ids)
        if missing:
            raise ValueError("以下窗 ID 在数据集中未找到：" + str(missing))
        if not resolved:
            raise ValueError("未能从窗 ID 解析出任何块号")
        fixed_val_blocks = resolved
        log(f"      按窗 ID 解析出验证块 {resolved}")

    if fixed_val_blocks is not None:
        val_blocks = sorted(set(fixed_val_blocks))
        if not set(val_blocks).issubset(np.unique(block)):
            raise ValueError(f"指定验证窗不在数据集中：{val_blocks}")
        is_val = np.isin(block, val_blocks)
        train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        tier_info = {}
    elif stratified:
        train_idx, val_idx, val_blocks, tier_info = split_by_block_stratified(
            label, block, val_fraction, seed)
    else:
        train_idx, val_idx, val_blocks = split_by_block(
            block, val_fraction, seed)
        tier_info = {}

    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError("训练窗和验证窗均须包含样本")
    if aligned_data is not None:
        mean, std, norm_pixels = fit_aligned_stats(feat, valid, *grid, train_idx)

    train_ds = AEFPatchDataset(feat, label, block, ids, mean, std,
                               train_idx, augment=augment, seed=seed,
                               crop_size=crop_size,
                               zero_ignore_input=zero_ignore_input, valid=valid, grid=grid)
    val_ds = AEFPatchDataset(feat, label, block, ids, mean, std,
                             val_idx, augment=False, seed=seed,
                             crop_size=None, zero_ignore_input=False, valid=valid, grid=grid)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)

    # 统计训练/验证的建筑占比，便于诊断
    def ratio_of(idx):
        lb = label[idx]
        v = int((lb != 255).sum())
        p = int((lb == 1).sum())
        return round(p / v, 4) if v else 0.0

    info = {
        "domain": domain,
        "n_total": int(len(feat)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "val_blocks": val_blocks,
        "in_channels": int(feat.shape[-1]),
        "patch": int(feat.shape[1]),
        "n_classes": 2,
        "building_ratio": ratio_of(np.arange(len(label))),
        "train_building_ratio": ratio_of(train_idx),
        "val_building_ratio": ratio_of(val_idx),
        "augment": bool(augment),
        "stratified": bool(stratified and fixed_val_blocks is None),
        "tiers": tier_info,
    }
    if aligned_data is not None:
        info["norm_pixels"] = norm_pixels
        info["train_blocks"] = np.unique(block[train_idx]).tolist()
        info["validation_mode"] = "unique_pixels"

    log(f"[AEF] {domain}  patch {info['n_total']}  "
        f"训练 {info['n_train']} / 验证 {info['n_val']}")
    log(f"      通道 {info['in_channels']}  尺寸 {info['patch']}")
    log(f"      建筑占比  训练 {info['train_building_ratio']*100:.2f}%  "
        f"验证 {info['val_building_ratio']*100:.2f}%")
    if fixed_val_blocks is not None:
        log(f"      固定验证窗 {val_blocks}")
    if tier_info:
        log(f"      验证块 {val_blocks}")
        log(f"        (密集 {len(tier_info['dense_blocks'])} / "
            f"中等 {len(tier_info['medium_blocks'])} / "
            f"稀疏 {len(tier_info['sparse_blocks'])} 块中按比例抽取)")
    log(f"      增强 {'开' if augment else '关'}  "
        f"分层抽样 {'开' if info['stratified'] else '关'}")

    return train_loader, val_loader, 2, info


if __name__ == "__main__":
    # 自检：直接调用 build_loaders 验证数据链路，不依赖命令行参数。
    # 若要对齐数据集做自检，可传入 --aligned-data 路径。
    import argparse as _ap

    _p = _ap.ArgumentParser(description="AEF 数据集自检")
    _p.add_argument("--aligned-data", default=None,
                    help="对齐 NPZ 路径；省略则用默认数据集")
    _p.add_argument("--val-blocks", type=int, nargs="+", default=None)
    _p.add_argument("--domain", default="wuhua")
    _a = _p.parse_args()

    train_loader, val_loader, nclass, info = build_loaders(
        domain=_a.domain, batch_size=4,
        augment=True, stratified=True,
        aligned_data=_a.aligned_data,
        fixed_val_blocks=_a.val_blocks)

    b = next(iter(train_loader))
    print()
    print("image", tuple(b["image"].shape), b["image"].dtype)
    print("label", tuple(b["label"].shape), b["label"].dtype)
    print("label 取值", torch.unique(b["label"]).tolist())
    print("image 范围 [%.3f, %.3f]"
          % (b["image"].min().item(), b["image"].max().item()))

    # 验证增强的几何一致性：标签随影像同步变换
    print()
    print("=== 增强一致性检查（同一 patch 的 4 种增强）===")
    ds = tr.dataset
    for ep in range(4):
        try:
            train_loader.dataset.set_epoch(ep)
        except AttributeError:
            pass
        ds.set_epoch(ep)
        s = ds[0]
        img = s["image"].numpy()
        lab = s["label"].numpy()
        print(f"  epoch {ep}: image {img.shape}  label {lab.shape}  "
              f"label 取值 {sorted(set(lab.ravel().tolist()))}")
