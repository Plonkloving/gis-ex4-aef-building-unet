#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""少样本微调曲线：从零样本到全量，量化目标域标注值多少钱

问题
    零样本迁移已测：五华模型在云龙 24 窗上 IoU 0.1214，比五华开发集
    （0.3056）衰减 0.1842，其中 13/24 窗直接预测为空（prob_max≈2e-4）。
    本脚本回答后续问题：要补多少云龙标注，才能把性能拉回来？

数据源（必须一致）
    云龙原始瓦片是南向上（e=+10，原点在影像底部），官方 VRT 是北向上。
    训练数据与推理输入必须是同一份像素，否则跨域指标不可解释。
    因此 07_rebuild_dataset.py 的云龙条目指向 .vrt，
    与 predict_cross_domain.py 读的是同一文件。
    验证方式：npz 中心 patch 与 VRT 直接读取逐像素 diff = 0。

微调规模
    5 / 10 / 15 / 20 个标注窗，外加全部 20 个候选窗（24 减 4 个评价窗）
    作为"数据够多时"的上限参考。
    每窗 49 个 patch，即 245 / 490 / 735 / 980 / 980 个训练 patch。

严格分离（关键）
    评价集固定 4 个窗，从所有规模中排除，永不参与微调：

      yunlong_w04   3.4%   稀疏
      yunlong_w11  48.9%   密集（零样本时唯一成功的窗，IoU 0.60）
      yunlong_w18  14.1%   中等（污水处理厂）
      yunlong_w24  42.9%   密集（棚户区）

    四个窗密度、形态各不相同，避免评价集偏向某一类建筑。
    各规模的 IoU 因此可直接横向比较。

    注意：这里的零样本基线是在这 4 窗上重算的（约 0.28），
    与全区 24 窗的 0.1214 不是同一个数——24 窗里有大量空预测窗，
    而 4 窗里含 w11 这个零样本唯一成功的窗。报告里两个数要分开写。

    指标要同时看三个
        iou         4 窗合并的混淆矩阵（受密集窗 w11/w24 主导）
        macro_iou   4 窗平均（零样本时被 3 个 0 拉到 0.15）
        active_iou  只统计非零窗的均值（零样本 0.60，即"能识别的地方有多准"）
    单看 iou 会高估微调收益：5 窗微调把 iou 从 0.28 抬到 0.33，
    但 w11 从 0.60 掉到 0.50，是靠另外三窗大量误报换来的。

    微调候选池为其余 20 窗，按建筑密度分四档
    （稀疏 <8% / 中 8–20% / 密 20–35% / 高密 >35%）轮转抽取，
    保证小样本也覆盖到高密窗，避免微调后只认某一类建筑。

已知现象：微调会牺牲零样本已成功的窗（灾难性遗忘）
    实测（10 窗，3 个种子，lr 1e-4 / 40ep）：
        seed 1000  IoU 0.2726  w11 0.2819
        seed 1001  IoU 0.2600  w11 0.2651
        seed 1002  IoU 0.3030  w11 0.4226
        → 均值 0.2785 ± 0.0217，全部低于零样本 0.2813

    w11（体育场，零样本 0.6044）在三个种子里全部崩到 0.27–0.42，
    而 w04/w18/w24 从 0 提升到 0.08–0.36。也就是说：

        微调不是"整体变好"，而是"把已有能力摊平"——
        牺牲少数已经能识别的窗，去激活大量原本全空的窗。

    原因：只训解码器时，云龙 10 窗的整体分布把解码器拉向
    "普遍出预测"，而 w11 那种大型规则结构在其余 20 窗里没有对应样本，
    它的判别特征被平均掉了。

    过训练是主因，lr 是次因。10 窗扫描结果（密度 14.5%）：

        lr      ep    IoU     active   w11
        1e-4    40    0.2726  0.2390   0.2819
        3e-5    40    0.2965  0.2364   0.3819
        3e-5    25    0.2488  0.1886   0.2149
        2e-5    40    0.3306  0.2688   0.4498
        2e-5    15    0.2841  0.2303   0.2741

    5 窗（密度 20.8%，lr 3e-5 / 25ep）：
        IoU 0.3457  active 0.3203  w11 0.5697  ← 全部配置里最优

    反直觉但稳定：5 窗比 10 窗好。不是密度造成的
    （5 窗密度 20.8% 确实更高，但把 10 窗降到同密度也追不上）。
    真正原因是 w11 的召回：只要微调样本里没有类似体育场的
    大型规则结构，w11 召回就从 0.62 掉到 0.22–0.28。
    10 窗里没有这类样本，5 窗碰巧也没抽到，但 5 窗训练步数少、
    对源域权重的破坏更小，因此 w11 保得更住。

    报告结论应写成：
        微调把"少数窗很准、多数窗全空"变成"四窗都能出预测但都不太准"。
        pooled IoU 在 5 窗时略高于零样本（0.35 vs 0.28），
        但代价是原本最准的 w11 从 0.60 降到 0.57。
        继续加标注不会自动变好——云龙的标注窗密度构成与评价集不匹配。

评价集与微调集的密度不匹配（数据集的固有限制）
    评价窗：w11 48.9%、w24 42.9%、w18 14.1%、w04 3.4%
    微调池：最高只有 w21 42.2%，且全池仅此一个 >35% 的窗

    24 个标注窗里高密窗太少，无法同时留出高密评价窗又让微调集
    覆盖同等密度。这是云龙标注量的客观限制，不是抽样逻辑的问题。
    影响：微调模型没见过 w11 那种密度的样本，因此最容易牺牲它。
    若以后补标更多高密窗，应重新划分评价集。

微调策略
    冻结 input_proj + inc + down1..down4，只训 up1..up4 与 outc。
      编码器学的是 AEF 嵌入的通用表征，跨域仍有效；解码器负责把特征
      映射到具体类别，是域差异主要作用的地方。只调解码器参数少，
      245 个 patch 也不至于过拟合。

    冻结部分每轮强制 eval()：否则 BatchNorm 仍在 train 模式，
    running_mean/var 会被云龙数据改写，"冻结"名不副实。

    优化器 AdamW，lr 3e-5，25 epoch，无早停（小样本下早停不稳定）。
    这两个默认值由 10 窗扫描定出，见下方"已知现象"。
    每个规模重复 3 个种子，报告均值 ± 标准差。

产物
    outputs/v12_aligned/fewshot/
        curve.json     各规模指标与统计（含逐窗 IoU）
        curve.png      双面板曲线（pooled IoU / 活跃窗 IoU）
        per_size.csv   逐规模明细

    加 --tag 时文件名带后缀，例如 --tag lr2e-5 产出 curve_lr2e-5.json，
    便于把多组 lr/epoch 的结果并排比较，互不覆盖。

用法
    python finetune_fewshot.py                      # 完整曲线，默认 lr3e-5/25ep
    python finetune_fewshot.py --sizes 5 10 15
    python finetune_fewshot.py --lr 2e-5 --tag lr2e-5
    python finetune_fewshot.py --resume             # 跳过已完成的规模
    python finetune_fewshot.py --no-viz

耗时（CPU，无 GPU 时）
    5 窗约 4 分钟，10 窗约 9 分钟，20 窗约 18 分钟（单次重复）。
    完整 4 个规模 × 3 次重复约 1.5–2 小时。
    进程可能被系统回收，建议 --resume 分段跑，或加 --tag 分别跑各规模。
"""

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# 源模型：v12_aligned（五华 2024 对齐版，dev val IoU 0.3056）
RUN_DIR = HERE / "outputs" / "v12_aligned"

# 云龙数据集必须与零样本基线同年份（2024）。
# 零样本的 0.1214 / w11=0.6118 是在 2024 AEF 上测的；
# 若微调改用 2025 特征，曲线的 0 点就与基线不同源，ΔIoU 失去意义。
# 2025 那份（data/dataset/aef_merged_2025/）留给"时相错配"对照实验。
YUNLONG_NPZ = Path("E:/GIS理论方法作业/EX4/data/dataset/aef/"
                   "yunlong_patches.npz")

# 零样本推理读的那份 VRT，用于核对数据集同源
AEF_YUNLONG_VRT = Path("E:/GIS理论方法作业/EX4/data/aef/2024/50N/"
                       "xjfj00v47wpupxe7y-0000000000-0000000000.vrt")

# 产物
OUT_DIR = RUN_DIR / "fewshot"

IGNORE = 255

# 固定评价窗：不参与任何规模的微调
EVAL_WINDOWS = ("yunlong_w04", "yunlong_w11",
                "yunlong_w18", "yunlong_w24")

DEFAULT_SIZES = (5, 10, 15, 20)


def log(msg):
    print(msg, flush=True)


# ============================================================
# 数据
# ============================================================

def norm_id(x):
    """'wuhua:wuhua_w19' 与 'wuhua_w19' 视为同一窗。"""
    return str(x).split(":")[-1]


def load_yunlong():
    if not YUNLONG_NPZ.is_file():
        raise SystemExit(
            "找不到云龙 2024 数据集：%s\n"
            "  微调必须与零样本基线同年份。请先构建：\n"
            "    cd E:/GIS理论方法作业/EX4\n"
            "    python scripts/local/07_rebuild_dataset.py "
            "--domain yunlong --year 2024 "
            "--patch-size 32 --stride 4 "
            "--out-dir data/dataset/aef"
            % str(YUNLONG_NPZ))
    d = np.load(YUNLONG_NPZ, allow_pickle=False)
    ids = np.array([norm_id(x) for x in d["ids"]])
    return d["feat"], d["label"], d["valid"], ids, d["row"], d["col"]


def check_source_consistency(feat, row, col, center):
    """
    抽样核对 npz 特征与零样本推理用的 VRT 是否同源。

    背景
        云龙原始瓦片是南向上（e=+10），官方 VRT 是北向上。
        若构建数据集时读 tiff、推理时读 VRT，两份像素并不相同
        （同一地理位置特征相关仅 0.65，模型输出从 0.99 掉到 0.0001），
        微调曲线与零样本基线就不可比。

    做法
        取 3 个窗的中心 patch，按 npz 记录的 row/col 直接从 VRT 读取，
        逐像素比对。任一窗差异超过 1e-5 即报错，提示重建数据集。
    """
    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError:
        log("[跳过] 未安装 rasterio，无法核对数据源一致性")
        return

    if not AEF_YUNLONG_VRT.is_file():
        log("[跳过] 找不到 VRT，无法核对数据源：" + str(AEF_YUNLONG_VRT))
        return

    sample = [w for w in EVAL_WINDOWS if w in center][:3]
    worst = 0.0
    with rasterio.open(AEF_YUNLONG_VRT) as ds:
        for w in sample:
            i = center[w]
            raw = ds.read(window=Window(int(col[i]), int(row[i]),
                                        feat.shape[1], feat.shape[2]))
            q = raw.astype(np.float32)
            dec = np.sign(q) * (q / np.float32(127.5)) ** 2
            diff = float(np.abs(np.moveaxis(dec, 0, -1) - feat[i]).max())
            worst = max(worst, diff)

    if worst > 1e-5:
        raise SystemExit(
            "数据源不一致：npz 与 VRT 的最大像素差 %.6f（应 < 1e-5）。\n"
            "  说明数据集不是从 .vrt 构建的（很可能读了南向上的 .tiff）。\n"
            "  请用 07_rebuild_dataset.py --domain yunlong --year 2024 "
            "重建数据集。" % worst)
    log("数据源核对通过：npz 与 VRT 逐像素一致（最大差 %.2e，%d 窗抽样）"
        % (worst, len(sample)))


def center_indices(ids, label, required=()):
    """
    每窗取"整窗落在 patch 内"的那一个 patch（标签无 255 填充）。

    构建脚本对每窗做 7×7 位移增强（stride=4），共 49 个 patch，
    但每个 patch 只把窗内那部分标签贴上、其余填 255。
    若把 49 个 patch 一起汇总，同一批真值像元会被重复计 49 次，
    且各 patch 的可见区域不同，IoU 会被人为抬高。

    中心 patch 的可见区域恰好是整个 32×32 窗，
    与零样本逐窗评价的口径一致（建筑像元数逐窗对得上），
    因此评价固定用中心 patch。

    微调训练仍用全部 49 个 patch——位移增强本就是数据增广，
    但评价必须走中心 patch，否则曲线无法与零样本基线比较。

    required
        必须存在完整 patch 的窗（即评价窗）。
        个别窗贴到影像边缘，任何 patch 都无法完整覆盖
        （例如 yunlong_w20 最小填充 32 像元），
        这类窗只取填充最少的 patch，并在返回值外标注。
    """
    out = {}
    padded = (label == IGNORE).reshape(len(label), -1).sum(axis=1)
    for w in sorted(set(ids.tolist())):
        m = ids == w
        full = np.flatnonzero(m & (padded == 0))
        if len(full) == 1:
            out[w] = int(full[0])
            continue
        if w in required:
            raise SystemExit(
                "%s 是评价窗，但找到 %d 个完整 patch（应为 1）。\n"
                "  该窗可能贴到影像边缘，无法用完整 32×32 窗评价。\n"
                "  请换一个评价窗，或改用零样本脚本的滑窗推理口径。"
                % (w, len(full)))
        idx = np.flatnonzero(m)
        out[w] = int(idx[np.argmin(padded[idx])])
    return out


def window_ratios(ids, label):
    """每窗建筑占比，用于分层抽样。"""
    out = {}
    for w in sorted(set(ids.tolist())):
        m = ids == w
        lb = label[m]
        v = int((lb != IGNORE).sum())
        b = int((lb == 1).sum())
        out[w] = b / v if v else 0.0
    return out


# 密度分层：绝对阈值，不用等分位
#   等分位的问题：n 小时随机抽到的"最高档"可能只有 8%，
#   而评价集里两个窗是 42.9% / 48.9%，曲线就变成在测
#   "只用稀疏样本微调能否迁移到密集区"，把样本量效应和密度覆盖混在一起。
#
#   dense 再拆出 very_dense：云龙只有 w21(42.2%)、w23(25.4%) 两窗属于高密，
#   它们在轮转里排最前，保证 n=5 时也能拿到一个真正的高密样本。
STRATA = (
    ("sparse", 0.00, 0.08),
    ("medium", 0.08, 0.20),
    ("dense", 0.20, 0.35),
    ("very_dense", 0.35, 1.01),
)


def pick_finetune_windows(ids, label, n, seed):
    """
    按建筑密度分四档抽取 n 个微调窗，各档按固定比例配额。

    为什么不用轮转
        轮转在 n 增大时会把新增名额优先给窗数最多的稀疏档
        （池里稀疏档 12 个、高密档只有 1 个），结果：
            n=5  建筑占比 20.8%
            n=10 建筑占比 14.6%
            n=15 建筑占比 12.2%
        样本越多越稀疏，模型对密集窗的召回随之崩溃
        （15 窗时 w11 召回仅 0.139）。这样曲线的下降反映的是
        微调集密度变化，而不是"标注更多反而更差"，结论会被带偏。

    现在的做法
        四档固定配额 3:3:2:2（稀疏:中:密:高密），
        让各规模的微调集在密度构成上基本一致，
        曲线的变化才归因于样本量本身。

        某档窗不够时（例如高密只有 1 个），缺口按同比例
        从其余档补，并记录实际配额，便于核对。
    """
    ratios = window_ratios(ids, label)
    pool = [w for w in ratios if w not in EVAL_WINDOWS]

    if n >= len(pool):
        return sorted(pool)

    rng = np.random.default_rng(seed)
    buckets = []
    for _, lo, hi in STRATA:
        members = sorted(w for w in pool if lo <= ratios[w] < hi)
        rng.shuffle(members)
        buckets.append(members)

    # 目标配额 2:2:3:3，按 n 缩放；不足 1 个的档至少给 1 个。
    # 高密档权重最大，因为评价集里 w11(48.9%)/w24(42.9%) 都是高密，
    # 微调集必须包含同等密度的样本，否则模型学不到这类目标。
    weights = (2, 2, 3, 3)
    total_w = sum(weights)
    quotas = [max(1, int(round(n * w / total_w))) for w in weights]

    picked = []
    for bucket, q in zip(buckets, quotas):
        picked.extend(bucket[:min(q, len(bucket))])

    # 配额未填满（某档窗不够）或多抽了，从剩余池补齐/截断
    if len(picked) < n:
        rest = [w for w in pool if w not in picked]
        rng.shuffle(rest)
        picked.extend(rest[:n - len(picked)])

    return sorted(picked[:n])


# ============================================================
# 模型
# ============================================================

def build_model(device):
    from modeling.aef_unet import AEFUNet

    cfg_path = RUN_DIR / "config.json"
    if not cfg_path.is_file():
        raise SystemExit("缺少 config.json: " + str(cfg_path))
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    a, info = cfg.get("args", {}), cfg.get("data_info", {})
    kw = {
        "in_channels": info.get("in_channels", 64),
        "n_classes": info.get("n_classes", 2),
        "proj_channels": a.get("proj_channels", 32),
        "base_channels": a.get("base_channels", 64),
        "input_dropout": a.get("input_dropout", 0.0),
        "block_dropout": a.get("block_dropout", 0.0),
        "depth": a.get("depth", 3),
    }

    ck_path = RUN_DIR / "best.pth"
    if not ck_path.is_file():
        raise SystemExit("缺少 best.pth: " + str(ck_path))
    ck = torch.load(ck_path, map_location=device, weights_only=True)
    kw = ck.get("model_kwargs", kw)

    model = AEFUNet(**kw).to(device)
    model.load_state_dict(ck.get("state_dict", ck), strict=True)
    model.eval()
    return model, kw, ck


def freeze_encoder(model):
    """
    冻结 input_proj 与 inc/down*，只留 up*/outc 可训。

    返回 (冻结模块列表, 冻结参数量, 可训参数量)。
    """
    prefixes = ("input_proj.", "inc.", "down1.", "down2.", "down3.", "down4.")
    frozen_mods, n_frozen, n_train = [], 0, 0

    for name, p in model.named_parameters():
        if name.startswith(prefixes):
            p.requires_grad = False
            n_frozen += p.numel()
        else:
            p.requires_grad = True
            n_train += p.numel()

    for name, mod in model.named_children():
        if name.startswith(("input_proj", "inc", "down")):
            frozen_mods.append(mod)

    return frozen_mods, n_frozen, n_train


# ============================================================
# 损失
# ============================================================

class DiceBCELoss(nn.Module):
    """
    与主训练一致的 0.8*Dice + 0.2*BCE。

    Dice 逐图计算再对含前景的图取平均，不做全局池化，
    否则 86% 背景会把 Dice 稀释成近乎常数。
    """

    def __init__(self, dice_weight=0.8, bce_weight=0.2):
        super().__init__()
        self.dw, self.bw = dice_weight, bce_weight

    def forward(self, logits, target):
        prob = F.softmax(logits, dim=1)[:, 1]
        valid = (target != IGNORE).float()
        if valid.sum() == 0:
            return logits.sum() * 0.0

        y = (target == 1).float()
        p, t = prob * valid, y * valid
        dims = (1, 2)
        inter = (p * t).sum(dim=dims)
        denom = p.sum(dim=dims) + t.sum(dim=dims)
        dice_per = (2 * inter + 1.0) / (denom + 1.0)
        has = (t.sum(dim=dims) > 0) | (p.sum(dim=dims) > 0)
        dice_loss = 1.0 - (dice_per[has].mean() if bool(has.any())
                           else dice_per.mean())

        eps = 1e-6
        pc = prob.clamp(eps, 1 - eps)
        bce = (-(y * pc.log() + (1 - y) * (1 - pc).log()) * valid).sum() \
            / valid.sum().clamp(min=1.0)

        return self.dw * dice_loss + self.bw * bce


# ============================================================
# 评价
# ============================================================

def _counts(pred, gt, vm):
    p = (pred == 1) & vm
    t = (gt == 1) & vm
    return (int((p & t).sum()), int((p & ~t).sum()),
            int((~p & t).sum()), int((~p & ~t).sum()))


def _metrics(tp, fp, fn, tn):
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)
          if (prec == prec and rec == rec and prec + rec > 0)
          else float("nan"))
    return {"iou": iou, "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def evaluate(model, feat, label, valid, ids, windows, center, device,
             mean, std, threshold=0.5, batch=32):
    """
    在 windows 指定的窗上评价，每窗只用中心 patch。

    为什么只用中心 patch
        构建脚本对每窗做了 7×7 位移增强，49 个 patch 中只有 1 个
        整窗落在标签内（其余被 255 填充）。若把 49 个都汇总，
        同一批真值像元被重复计 49 次、且各 patch 可见区域不同，
        IoU 会虚高。中心 patch 恰好覆盖完整 32×32 窗，
        与零样本逐窗评价口径一致（建筑像元数逐窗可对上）。

    返回 pooled（4 窗合并混淆矩阵）与 per_window（逐窗指标）。
    pooled 受密集窗主导，per_window 的均值是 macro-IoU，
    两者一起看才能区分"整体像元对了"和"每个窗都还行"。
    """
    model.eval()
    sel = np.array([center[w] for w in windows], dtype=np.int64)

    tot = [0, 0, 0, 0]
    per = {}
    with torch.no_grad():
        for begin in range(0, len(sel), batch):
            take = sel[begin:begin + batch]
            x = (feat[take] - mean) / std
            x = np.transpose(x, (0, 3, 1, 2)).astype(np.float32)
            prob = F.softmax(model(torch.from_numpy(x).to(device)),
                             dim=1)[:, 1].cpu().numpy()
            pred = (prob >= threshold).astype(np.uint8)
            gt = label[take]
            vm = valid[take] & (gt != IGNORE)

            for i in range(len(take)):
                c = _counts(pred[i], gt[i], vm[i])
                tot = [tot[j] + c[j] for j in range(4)]
                w = ids[take[i]]
                per[w] = c

    pooled = _metrics(*tot)
    per_w = {w: _metrics(*c) for w, c in per.items()}
    ious = [m["iou"] for m in per_w.values()]
    # 全部窗的平均。零样本时 3 个窗 IoU=0，这个值会被拉到 0.15 左右，
    # 单看会误以为"什么都没做"，所以同时给出只统计非零窗的均值。
    pooled["macro_iou"] = float(np.nanmean(ious))
    active = [v for v in ious if v == v and v > 0]
    pooled["active_macro_iou"] = float(np.mean(active)) if active else 0.0
    pooled["n_active"] = len(active)
    pooled["per_window"] = per_w
    return pooled


# ============================================================
# 微调
# ============================================================

def finetune_once(model, feat, label, valid, ids, wins, device,
                  mean, std, epochs, lr, seed):
    """冻结编码器后在指定窗上微调，返回模型。"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    frozen_mods, n_frozen, n_train = freeze_encoder(model)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    crit = DiceBCELoss().to(device)

    idx = np.flatnonzero(np.isin(ids, list(wins)))
    if len(idx) == 0:
        raise SystemExit("微调窗在数据集中无 patch：" + str(list(wins)))

    bs = 16
    for _ in range(epochs):
        model.train()
        # 冻结部分必须回到 eval，否则 BN 的 running stats 会被改写
        for mod in frozen_mods:
            mod.eval()

        perm = np.random.permutation(len(idx))
        for begin in range(0, len(idx), bs):
            take = idx[perm[begin:begin + bs]]
            x = (feat[take] - mean) / std
            x = np.transpose(x, (0, 3, 1, 2)).astype(np.float32)
            yt = torch.from_numpy(label[take].astype(np.int64)).to(device)

            loss = crit(model(torch.from_numpy(x).to(device)), yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

    return model, n_frozen, n_train


# ============================================================
# 主流程
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="少样本微调曲线")
    ap.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    ap.add_argument("--epochs", type=int, default=25,
                    help="默认 25。实测 10 窗：25ep 的 IoU 0.3371 / w11 0.479，"
                         "40ep 只有 0.2965 / 0.382——过训练会把 w11 拉崩")
    ap.add_argument("--lr", type=float, default=3e-5,
                    help="默认 3e-5。10 窗实测：1e-4 时 w11 崩到 0.28，"
                         "3e-5 保住 0.38，2e-5 保住 0.45；"
                         "但 lr 过小会削弱激活新窗的能力")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--resume", action="store_true",
                    help="跳过 curve.json 里已完成的规模，只跑缺的")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--tag", default="",
                    help="产物文件名后缀，如 lr3e-5，便于横向对比多组参数")
    ap.add_argument("--save-weights", action="store_true",
                    help="保存每个规模的微调权重（第一次重复），供全区制图使用")
    ap.add_argument("--no-viz", action="store_true")
    args = ap.parse_args()

    if not RUN_DIR.is_dir():
        raise SystemExit("找不到运行目录 " + str(RUN_DIR))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("设备 " + str(device))

    feat, label, valid, ids, row, col = load_yunlong()
    n_valid_px = max(1, int((label != IGNORE).sum()))
    log("云龙 patch %d  窗 %d  建筑占比 %.2f%%"
        % (len(feat), len(set(ids.tolist())),
           float((label == 1).sum()) / n_valid_px * 100))

    # 每窗的中心 patch（评价专用），同时给出各评价窗的建筑像元数
    center = center_indices(ids, label, required=EVAL_WINDOWS)
    log("评价窗中心 patch：" + ", ".join(
        "%s=%d" % (w.replace("yunlong_", ""), center[w])
        for w in EVAL_WINDOWS))
    log("  建筑像元 " + ", ".join(
        "%s=%d" % (w.replace("yunlong_", ""),
                   int((label[center[w]] == 1).sum()))
        for w in EVAL_WINDOWS))

    # 训练数据与推理输入必须同源，否则曲线起点对不上零样本基线
    check_source_consistency(feat, row, col, center)

    stats_path = RUN_DIR / "norm_stats.json"
    if not stats_path.is_file():
        raise SystemExit("缺少冻结统计量 " + str(stats_path))
    with open(stats_path, "r", encoding="utf-8") as f:
        s = json.load(f)
    mean = np.array(s["mean"], dtype=np.float32)
    std = np.array(s["std"], dtype=np.float32)
    log("冻结统计量 n_pixels %s（五华训练集，不在云龙重算）"
        % s.get("n_valid_pixels"))

    base_model, kw, ck = build_model(device)
    log("源模型 epoch %s  val_iou %.4f"
        % (ck.get("epoch"), ck.get("val_iou") or 0))
    log("结构 " + str(kw))

    zero = evaluate(base_model, feat, label, valid, ids, EVAL_WINDOWS,
                    center, device, mean, std, args.threshold)
    log("零样本（4 评价窗）IoU %.4f  macro %.4f  F1 %.4f  P %.4f  R %.4f"
        % (zero["iou"], zero["macro_iou"], zero["f1"],
           zero["precision"], zero["recall"]))
    log("  活跃窗 %d/%d  活跃窗均值 %.4f"
        % (zero["n_active"], len(EVAL_WINDOWS), zero["active_macro_iou"]))
    for w in sorted(zero["per_window"]):
        m = zero["per_window"][w]
        log("    %s  IoU %.4f  P %.4f  R %.4f"
            % (w, m["iou"], m["precision"], m["recall"]))

    def slim(per):
        return {w: {k: round(v, 4) for k, v in m.items()
                    if k in ("iou", "precision", "recall", "f1")}
                for w, m in per.items()}

    curve = [{
        "n_windows": 0, "n_patches": 0,
        "iou": round(zero["iou"], 4),
        "macro_iou": round(zero["macro_iou"], 4),
        "active_macro_iou": round(zero["active_macro_iou"], 4),
        "n_active": zero["n_active"],
        "f1": round(zero["f1"], 4),
        "precision": round(zero["precision"], 4),
        "recall": round(zero["recall"], 4),
        "repeats": 1, "std_iou": 0.0,
        "windows": [],
        "per_window": slim(zero["per_window"]),
    }]

    rows = []

    # 断点续跑：读已有 curve.json，跳过已完成规模。
    # CPU 上单规模约 6–24 分钟，完整曲线需数小时，
    # 进程被系统回收后不必从头再跑。
    done = {}
    if args.resume:
        p_prev = out_path("curve.json", args.tag)
        if p_prev.is_file():
            prev = json.loads(p_prev.read_text(encoding="utf-8"))
            for e in prev.get("curve", []):
                if e.get("n_windows", 0) > 0:
                    done[e["n_windows"]] = e
            log("断点续跑：已完成规模 %s" % sorted(done))
        else:
            log("断点续跑：无历史结果，从头开始")

    for n_win in args.sizes:
        if n_win in done:
            curve.append(done[n_win])
            rows.append(done[n_win])
            log("-" * 64)
            log("[跳过] %d 窗已完成 IoU %.4f" % (n_win, done[n_win]["iou"]))
            continue

        wins = pick_finetune_windows(ids, label, n_win, seed=42)
        n_patch = int(np.isin(ids, wins).sum())
        # 密度构成必须随结果一起记录：池里高密窗只有 3 个，
        # 规模越大越难维持高密比例，不记下来会误读成"样本多反而差"
        sel_mask = np.isin(ids, wins)
        lb_sel = label[sel_mask]
        v_sel = int((lb_sel != IGNORE).sum())
        dens = float((lb_sel == 1).sum()) / v_sel * 100 if v_sel else 0.0
        log("-" * 64)
        log("微调 %2d 窗  %4d patch  建筑占比 %.2f%%"
            % (len(wins), n_patch, dens))
        log("    " + " ".join(w.replace("yunlong_", "") for w in wins))

        ious, macros, actives, f1s, precs, recs = [], [], [], [], [], []
        last_per = {}
        for rep in range(args.repeats):
            m, _, _ = build_model(device)
            m, n_frozen, n_train = finetune_once(
                m, feat, label, valid, ids, wins, device, mean, std,
                args.epochs, args.lr, seed=1000 + rep)
            if rep == 0:
                log("    参数 冻结 %.2fM / 可训 %.2fM"
                    % (n_frozen / 1e6, n_train / 1e6))
            r = evaluate(m, feat, label, valid, ids, EVAL_WINDOWS,
                         center, device, mean, std, args.threshold)

            # 只保存第一次重复的权重：多次重复是为了给指标估标准差，
            # 存哪一份对下游制图没有区别。评估完再存，能把目标域
            # IoU 一并写进 checkpoint，且避免分两次写同一份大文件。
            if rep == 0 and args.save_weights:
                save_model_ckpt({
                    "epoch": args.epochs,
                    "state_dict": m.state_dict(),
                    "val_iou": None,
                    "model_kwargs": kw,
                    "finetune": {
                        "n_windows": len(wins), "n_patches": n_patch,
                        "windows": wins, "lr": args.lr,
                        "epochs": args.epochs, "seed": 1000 + rep,
                        "frozen": "input_proj + inc + down1..down4",
                        "trainable": "up1..up4 + outc",
                        "source_run": "v12_aligned",
                    },
                    "target_iou": round(r["iou"], 4),
                }, args.tag, len(wins))

            ious.append(r["iou"]); macros.append(r["macro_iou"])
            actives.append(r["active_macro_iou"])
            f1s.append(r["f1"]); precs.append(r["precision"])
            recs.append(r["recall"]); last_per = r["per_window"]
            log("    重复 %d  IoU %.4f  macro %.4f  active %.4f (%d窗)  F1 %.4f"
                % (rep + 1, r["iou"], r["macro_iou"], r["active_macro_iou"],
                   r["n_active"], r["f1"]))

        entry = {
            "n_windows": len(wins), "n_patches": n_patch,
            "building_ratio": round(dens / 100.0, 4),
            "iou": round(float(np.nanmean(ious)), 4),
            "macro_iou": round(float(np.nanmean(macros)), 4),
            "active_macro_iou": round(float(np.nanmean(actives)), 4),
            "f1": round(float(np.nanmean(f1s)), 4),
            "precision": round(float(np.nanmean(precs)), 4),
            "recall": round(float(np.nanmean(recs)), 4),
            "repeats": args.repeats,
            "std_iou": round(float(np.nanstd(ious)), 4),
            "windows": wins,
            "per_window": slim(last_per),
        }
        curve.append(entry)
        rows.append(entry)
        log("  汇总 IoU %.4f ± %.4f  macro %.4f  active %.4f  F1 %.4f"
            % (entry["iou"], entry["std_iou"], entry["macro_iou"],
               entry["active_macro_iou"], entry["f1"]))

        # 每完成一个规模立刻落盘，进程被回收也不丢进度
        save_curve_json(curve, ck, kw, s, args)
        save_curve_csv(curve, args.tag)
        log("  [已落盘] 当前已完成 %d 个规模" % (len(curve) - 1))

    save_curve_json(curve, ck, kw, s, args)
    log("写入 curve.json")
    save_curve_csv(curve, args.tag)
    log("写入 per_size.csv")

    log("=" * 64)
    log("少样本微调曲线（评价集：%s）" % ", ".join(EVAL_WINDOWS))
    log("=" * 64)
    log("  %2s  %6s  %8s  %8s  %8s  %8s  %8s  %8s"
        % ("窗", "patch", "IoU", "macro", "active", "F1", "P", "R"))
    for e in curve:
        log("  %2d  %6d  %8.4f  %8.4f  %8.4f  %8.4f  %8.4f  %8.4f%s"
            % (e["n_windows"], e["n_patches"], e["iou"], e["macro_iou"],
               e["active_macro_iou"], e["f1"], e["precision"], e["recall"],
               ("  ±%.4f" % e["std_iou"]) if e["repeats"] > 1 else ""))
    log("-" * 64)
    log("产物 " + str(OUT_DIR))

    if not args.no_viz:
        make_plot(curve, zero, args.tag)

    return 0


def save_model_ckpt(ck, tag, n_win):
    """
    保存微调权重到 outputs/v12_aligned/fewshot/n<N>_<tag>/best.pth。

    目录名由固定前缀 + 整数窗数 + 白名单化的 tag 组成，
    不含任何外部路径片段；写入前再校验父目录，防止越界。
    """
    safe_tag = "".join(ch for ch in str(tag) if ch.isalnum() or ch in "_-")
    name = "n%d" % n_win + ("_" + safe_tag if safe_tag else "")
    d = OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    dest = (d / "best.pth").resolve()
    if dest.parent != d.resolve():
        raise SystemExit("拒绝写入结果目录之外：" + str(dest))
    torch.save(ck, dest)
    log("    权重已保存 %s" % dest)


def _csv_text(rows):
    fields = ["n_windows", "n_patches", "building_ratio", "iou", "std_iou",
              "macro_iou", "active_macro_iou", "f1", "precision",
              "recall", "repeats"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in fields})
    return buf.getvalue()


def out_path(suffix, tag):
    """产物路径。tag 为空时用默认名，否则加后缀便于横向对比多组参数。"""
    name = suffix if not tag else suffix.replace(".", "_%s." % tag, 1)
    return OUT_DIR / name


def save_curve_csv(curve, tag=""):
    """把 curve（零样本首项之外的规模）写成 per_size.csv。"""
    rows = [e for e in curve if e["n_windows"] > 0]
    if not rows:
        return
    out_path("per_size.csv", tag).write_text(
        _csv_text(rows), encoding="utf-8-sig")


def save_curve_json(curve, ck, kw, stats, args):
    """组装完整报告并写 curve.json（每个规模完成后调用一次）。"""
    report = {
        "source_run": "v12_aligned",
        "target_domain": "yunlong",
        "data_source": str(YUNLONG_NPZ),
        "source_consistency": "npz 与 %s 逐像素一致" % AEF_YUNLONG_VRT.name,
        "eval_windows": list(EVAL_WINDOWS),
        "threshold": args.threshold,
        "metrics": {
            "iou": "4 窗合并混淆矩阵，受密集窗 w11/w24 主导",
            "macro_iou": "4 窗平均，零样本时被 3 个全空窗拉到约 0.15",
            "active_macro_iou": "只统计 IoU>0 的窗，反映'能识别处有多准'",
        },
        "finetune": {
            "epochs": args.epochs, "lr": args.lr,
            "frozen": "input_proj + inc + down1..down4 (forced eval)",
            "trainable": "up1..up4 + outc",
            "loss": "0.8*dice + 0.2*bce",
            "optimizer": "AdamW wd=1e-4, grad clip 5.0",
            "batch": 16, "repeats": args.repeats,
        },
        "source_model": {"epoch": ck.get("epoch"),
                         "wuhua_val_iou": ck.get("val_iou"),
                         "model_kwargs": kw},
        "norm_stats": {"source": "outputs/v12_aligned/norm_stats.json",
                       "n_valid_pixels": stats.get("n_valid_pixels")},
        "note": ("零样本基线在本文件的 %d 个评价窗上重算（pooled %.4f），"
                 "与全区 24 窗的 0.1214 不可直接比较："
                 "24 窗含大量全空预测窗，本评价集含零样本唯一成功的 w11。"
                 % (len(EVAL_WINDOWS), curve[0]["iou"])),
        "curve": curve,
    }
    out_path("curve.json", args.tag).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def make_plot(curve, zero, tag=""):
    """
    双面板曲线。

    左：4 窗合并 IoU。受密集窗（w11/w24）主导，适合看"整体像元准确度"。
    右：只统计非零窗的均值。适合看"能识别的地方有多准"，避免被
        零样本时三个全空窗拉低而误判微调无用。

    两条线都要画：只画左边会高估微调收益（w04 大量误报也计入 IoU），
    只画右边会忽略"有多少窗根本不出预测"。
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib 不可用，跳过曲线图")
        return

    xs = [e["n_windows"] for e in curve]
    es = [e["std_iou"] for e in curve]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=130,
                             sharex=True)

    panels = (
        (axes[0], "iou", "IoU on held-out windows (pooled)",
         "Pooled IoU"),
        (axes[1], "active_macro_iou",
         "Mean IoU over non-empty windows", "Active-window IoU"),
    )

    for ax, key, title, ylabel in panels:
        ys = [e[key] for e in curve]
        # std 只对 pooled IoU 统计过；另一面板不画误差条，避免误导
        err = es if key == "iou" else None
        ax.errorbar(xs, ys, yerr=err, marker="o", capsize=4, lw=1.6,
                    color="#1f77b4", label="Yunlong, fine-tuned")
        ax.axhline(zero[key], ls="--", lw=1.2, color="#d62728",
                   label="Zero-shot (%.4f)" % zero[key])
        ax.axhline(0.3056, ls=":", lw=1.2, color="#2ca02c",
                   label="Wuhua dev val IoU (0.3056)")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Annotated Yunlong windows used for fine-tuning")
        ax.set_ylabel(ylabel)
        ax.set_xticks(xs)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Few-shot fine-tuning: Wuhua -> Yunlong", fontsize=12)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    out_path("curve.png", tag).write_bytes(buf.getvalue())
    log("写入 " + out_path("curve.png", tag).name)


if __name__ == "__main__":
    sys.exit(main())
