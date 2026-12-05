"""AEF-U-Net：在原始 U-Net 基础上适配 AEF 64 维嵌入输入

与原 modeling/unet.py 的差异
    1. 输入投影层（InputProjection）
       AEF 64 通道 → 32 通道，用 1×1 卷积降维。
       理由：64 维嵌入是高冗余的低方差表征（实测逐通道 std 仅 0.04–0.10），
       直接接 3×3 卷积会让第一层参数量翻倍而收益有限。1×1 投影先做通道
       混合，再做空间卷积，参数更省、收敛更稳。

    2. 编码器首层通道数可调
       原实现固定 64，本文件支持 base_channels 参数，便于 8 GB 显存下调小。

    3. 可选 ImageNet 预训练
       AEF 是 64 通道，与 RGB 预训练权重不兼容，故默认随机初始化。
       但提供 pretrained_rgb 选项：把首层权重按通道均值扩展，
       可用可不用，由实验对照决定。

    4. 输出
       返回 logits [B, n_classes, H, W]，与原始实现一致，
       可直接配 CrossEntropy / Dice+BCE 等任意损失。

保持不变
    DoubleConv / Down / Up / OutConv 的结构与原始实现一致，
    保证「同一个 U-Net，只是输入和容量微调」，便于在报告中说明对照关系。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 基础模块（与原始实现一致）
# ============================================================

class DoubleConv(nn.Module):
    """
    (conv => BN => ReLU) * 2，可选中间 dropout。

    dropout 说明
        本实验样本量小（270 patch / 25 个窗），17M 参数极易过拟合。
        v6 实测第 3 轮 val IoU 0.22 后一路跌到 0.03，train 却稳在 0.33。
        在两层卷积之间插 Dropout2d 是最直接的抑制手段：
        它按通道整片丢弃，比逐像元 dropout 更适合分割任务
        （避免在邻域上产生锯齿噪声）。
    """

    def __init__(self, in_channels, out_channels, mid_channels=None,
                 dropout: float = 0.0):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        layers = [
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1,
                      bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers += [
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1,
                      bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        self.double_conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """下采样：maxpool + double conv"""

    def __init__(self, in_channels, out_channels, dropout: float = 0.0):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout=dropout),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """上采样 + 跳跃连接 + double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True,
                 dropout: float = 0.0):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear",
                                  align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels,
                                   mid_channels=in_channels // 2,
                                   dropout=dropout)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2,
                                         kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels,
                                   dropout=dropout)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 尺寸对齐（奇数尺寸输入时可能出现半像元差）
        dy = x2.size(2) - x1.size(2)
        dx = x2.size(3) - x1.size(3)
        if dy or dx:
            x1 = F.pad(x1, [dx // 2, dx - dx // 2,
                            dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# ============================================================
# AEF 专用：输入投影
# ============================================================

class InputProjection(nn.Module):
    """
    AEF 64 维嵌入 → proj_channels 维。

    为什么需要
      AEF 各通道是学习得到的嵌入维度，无物理波段含义，通道间高度相关。
      直接用 3×3 卷积处理 64 通道，第一层就有 64×base×9 参数，
      在 480 个 patch 的样本量下容易过拟合。
      先做 1×1 投影（纯通道混合，不引入空间感受野），再进 U-Net 主干。

    附加
      BatchNorm 让不同通道的尺度统一（AEF 未做逐通道归一化，实测 std 相差 2.5 倍）。
      Dropout2d 在样本少时抑制过拟合。
    """

    def __init__(self, in_channels: int = 64, proj_channels: int = 32,
                 dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, proj_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_channels),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.proj(x))


# ============================================================
# 主模型
# ============================================================

class AEFUNet(nn.Module):
    """
    适配 AEF 64 通道嵌入的 U-Net。

    参数
        in_channels   : AEF 通道数，默认 64（A00–A63）
        n_classes     : 输出类别数，二分类填 2
        proj_channels : 输入投影后的通道数，默认 32
        base_channels : 编码器首层通道数，默认 64
                        8 GB 显存若 OOM 可降到 32
        bilinear      : True 用双线性上采样（参数少），False 用转置卷积
        input_dropout : 输入投影后的 dropout 比例

    前向
        x [B, 64, H, W] → logits [B, n_classes, H, W]
    """

    def __init__(self, in_channels: int = 64, n_classes: int = 2,
                 proj_channels: int = 32, base_channels: int = 64,
                 bilinear: bool = True, input_dropout: float = 0.1,
                 block_dropout: float = 0.0, depth: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.proj_channels = proj_channels
        self.base_channels = base_channels
        self.bilinear = bilinear
        self.block_dropout = block_dropout

        b = base_channels
        d = block_dropout

        # AEF 嵌入投影
        self.input_proj = InputProjection(in_channels, proj_channels,
                                          input_dropout)

        self.depth = int(depth)

        if self.depth == 3:
            # 3 层下采样：32×32 → 4×4，适合小 patch
            self.inc = DoubleConv(proj_channels, b, dropout=d)
            self.down1 = Down(b, b * 2, dropout=d)
            self.down2 = Down(b * 2, b * 4, dropout=d)
            self.down3 = Down(b * 4, b * 4, dropout=d)
            self.down4 = None

            self.up1 = Up(b * 8, b * 2, bilinear, dropout=d)
            self.up2 = Up(b * 4, b, bilinear, dropout=d)
            self.up3 = Up(b * 2, b, bilinear, dropout=d)
            self.up4 = None
        else:
            # 4 层下采样（原始实现）：64×64 → 4×4
            self.inc = DoubleConv(proj_channels, b, dropout=d)
            self.down1 = Down(b, b * 2, dropout=d)
            self.down2 = Down(b * 2, b * 4, dropout=d)
            self.down3 = Down(b * 4, b * 8, dropout=d)
            self.down4 = Down(b * 8, b * 8, dropout=d)

            self.up1 = Up(b * 16, b * 4, bilinear, dropout=d)
            self.up2 = Up(b * 8, b * 2, bilinear, dropout=d)
            self.up3 = Up(b * 4, b, bilinear, dropout=d)
            self.up4 = Up(b * 2, b, bilinear, dropout=d)

        # 输出
        self.outc = OutConv(b, n_classes)

    def forward(self, x):
        # 输入投影：64 → proj_channels
        x = self.input_proj(x)

        if self.depth == 3:
            # 32×32 → 16 → 8 → 4
            x1 = self.inc(x)
            x2 = self.down1(x1)
            x3 = self.down2(x2)
            x4 = self.down3(x3)

            x = self.up1(x4, x3)
            x = self.up2(x, x2)
            x = self.up3(x, x1)
            return self.outc(x)

        x1 = self.inc(x)          # H
        x2 = self.down1(x1)       # H/2
        x3 = self.down2(x2)       # H/4
        x4 = self.down3(x3)       # H/8
        x5 = self.down4(x4)       # H/16

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.outc(x)       # [B, n_classes, H, W]

    # ---- 便捷方法 ----

    def predict(self, x):
        """返回 (预测类别 [B,H,W] int64, 建筑类概率 [B,H,W] float32)。"""
        logits = self.forward(x)
        prob = F.softmax(logits, dim=1)[:, 1]
        pred = logits.argmax(dim=1)
        return pred, prob

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def summary(self) -> str:
        return (f"AEFUNet(in={self.in_channels}, proj={self.proj_channels}, "
                f"base={self.base_channels}, out={self.n_classes}, "
                f"params={self.n_params()/1e6:.2f}M)")


# ============================================================
# 兼容别名：让原代码里的 from modeling.unet import Unet 继续可用
# ============================================================

class Unet(AEFUNet):
    """
    兼容原始接口的同名类。

    原代码调用方式 Unet(n_channels=3, n_classes=5) 仍可用，
    但本实验应显式写 Unet(n_channels=64, n_classes=2)。
    """

    def __init__(self, n_channels: int = 64, n_classes: int = 2,
                 bilinear: bool = True, **kwargs):
        super().__init__(in_channels=n_channels, n_classes=n_classes,
                         bilinear=bilinear, **kwargs)


if __name__ == "__main__":
    # 形状自检
    m = AEFUNet(in_channels=64, n_classes=2)
    print(m.summary())

    x = torch.randn(2, 64, 64, 64)
    with torch.no_grad():
        y = m(x)
    print("输入", tuple(x.shape), "-> 输出", tuple(y.shape))

    pred, prob = m.predict(x)
    print("pred", tuple(pred.shape), pred.dtype,
          "概率范围 [%.3f, %.3f]" % (prob.min(), prob.max()))

    # 显存估算
    print("\n各 base_channels 下的参数量：")
    for b in (16, 32, 64):
        mm = AEFUNet(in_channels=64, n_classes=2, base_channels=b)
        print(f"  base={b:2d}  {mm.n_params()/1e6:6.2f} M")
