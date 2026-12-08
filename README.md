# AEF + U-Net 建筑提取与零样本迁移

以 **AlphaEarth Foundations (AEF) 年度 64 维卫星嵌入**为输入，训练 U-Net 在昆明市五华区提取建筑物；以徐州市云龙区作为零样本迁移目标域。

数据来源：[Taylor Geospatial Institute / Source Cooperative AEF v1 Annual](https://source.coop/tge-labs/aef)，2024 年度，10 m 分辨率。

## 结果摘要

| 指标 | v12（标签错位） | **v12_aligned（标签对齐）** |
|---|---|---|
| 验证 IoU | 0.198 | **0.306** |
| 验证 F1 | 0.331 | **0.468** |
| 验证 Precision | 0.212 | **0.435** |
| 验证 Recall | 0.752 | 0.507 |
| 训练 IoU | 0.478 | 0.434 |

*验证集 3 个空间块（4 / 30 / 34），147 个 patch。*

**核心结论**：AEF 10 m 嵌入能可靠识别**成片建成区**（密集厂区单窗 IoU 达 0.54），但难以稳定识别**零散单体建筑**。这与 AEF 作为区域级地表表征的设计定位一致——它是语义嵌入而非高分辨率影像。

> **第二轮：少样本微调**（详见 [docs/第二轮_少样本微调.md](docs/第二轮_少样本微调.md)）
>
> 零样本在云龙 24 窗上 IoU 0.1214，其中 13 窗直接预测为空。补 5 个云龙标注窗做解码器微调后，4 个留出窗的 IoU 从 0.2813 升到 0.3457，但 w11 从 0.6044 降到 0.5697；继续加到 10/15/20 窗反而回落到 0.25 左右。
>
> 结论：零样本失败源于决策边界未适配而非特征不可用；微调是"把已有能力摊平"（牺牲少数已成功的窗去激活大量全空窗），加标注不会自动变好——云龙高密标注窗太少，微调池无法覆盖评价集的密度。
>
> **全区制图**：用 5 窗微调权重对云龙区（113.55 km²）做全域推理，建筑占比从零样本的 0.90% 升到 15.90%（1.03 → 18.06 km²），两版二值 IoU 仅 0.0247。
>
> **600 点抽样验证**（人工判读，盲判、均匀随机）：区内精确率 **0.580**（95% CI 0.47–0.68）、召回率 0.392、总体精度 0.821。按精确率换算，真实建筑约 **8.91 km²（7.85%）**，模型报 15.9%，虚高约一倍。
>
> 关键更正：微调图看似"撒盐"但**不是多报**——精确率 0.58 说明斑点约六成是真的，缺陷在**漏报**（六成真实建筑未检出）。窗级 P=0.417/R=0.669 与全区 P=0.580/R=0.392 偏差方向相反，说明**评价跨域迁移不能只看少数标注窗**。

## 方法要点

| 环节 | 做法 | 理由 |
|---|---|---|
| 特征 | AEF 64 维（A00–A63），10 m | 用嵌入替代多光谱，检验基础模型表征能力 |
| 解码 | 先掩膜 `-128`，再 `sign(q)×(q/127.5)²` | 顺序反了会把无值解成 +1.008 的正常数值 |
| 标签 | labelme + SAM2 交互式标注，48 个 320 m 窗 | SAM 单栋点选约 2–3 秒，比手绘快 3–4 倍 |
| 栅格化 | 多边形投影到 AEF 10 m 网格，覆盖 ≥30% 记 1 | 0.5 m 影像上描绘的边界略小于真实屋顶，用 50% 会低估小建筑 |
| 滑窗 | 每窗 stride 4 滑出 49 个 32×32 patch，共 1470 个 | 标签区位置随裁剪平移，切断「中心方形 = 建筑」的位置捷径 |
| 模型 | U-Net 3 层下采样（32×32→4×4），4.3 M 参数 | 32×32 输入用 4 层会退到 2×2，特征表达不足 |
| 损失 | 0.8 × Dice + 0.2 × BCE，逐图计算 Dice | 建筑仅占 8.67%，逐图 Dice 避免被 92% 背景稀释 |
| 划分 | 按空间块分层抽样，零建筑块不进验证集 | 否则验证集建筑占比仅 1%，全预测 0 即 99% 准确率 |
| 归一化 | 逐通道 z-score，**统计量只用五华训练 patch** | 合并两区会泄漏目标域信息，零样本结论失效 |

## 目录结构

```
├── scripts/local/           数据处理流程（按编号顺序执行）
│   ├── 01_select_tiles.py       AEF 瓦片筛选
│   ├── 02_check_tiles.py        瓦片就位核对
│   ├── 03_build_aef.py          VRT 裁剪、掩膜、解码
│   ├── 04_verify_aef.py         成品验收
│   ├── 05_build_labels.py       标签栅格化
│   ├── 06_build_aef_dataset.py  早期数据集构建（64×64 patch）
│   ├── 07_rebuild_dataset.py    当前数据集构建（32×32 patch，stride 4）
│   └── ...
├── scripts/AEF-U-NET/       U-Net 训练与推理
│   ├── aef_dataset.py           数据集、分层划分、几何增强
│   ├── modeling/aef_unet.py     AEF 适配的 U-Net（输入投影 + 可配深度）
│   ├── train_aef.py             训练脚本
│   ├── predict.py               验证集可视化 + 全区推理
│   ├── predict_tiled.py         分块推理（支持中断续跑）
│   ├── predict_cross_domain.py  零样本跨域推理与评价
│   ├── finetune_fewshot.py      少样本微调曲线（冻结编码器）
│   ├── eval_bidirectional.py    微调后源域/目标域双向评估
│   ├── map_yunlong_fewshot.py   云龙区制图对比（边界裁剪 + 四联图）
│   ├── build_verify_web.py      抽样验证：抽样 + 切片 + 判读页
│   ├── eval_verify.py           抽样验证：读答案算指标
│   ├── viz_compare.py           AEF 特征与二分类结果对比图
│   └── outputs/v12_aligned/     最优模型、制图结果、微调与迁移指标
├── data/
│   ├── boundary/                两区行政边界
│   ├── aligned_existing/        每窗的 AEF 网格定义
│   ├── label/unet_labels/       五华 48 窗的 0/1 标签栅格
│   └── label_xz/                云龙 24 窗标注（JSON）与标签栅格
├── docs/
│   ├── labelme_SAM环境说明.md   标注环境搭建（含三个版本兼容坑）
│   └── 第二轮_少样本微调.md      微调曲线、ΔIoU 分解、数据源一致性修复
├── 实验四_实验方案.md
└── 实验四_实验方案（修订稿）.md
```

## 需要自行获取的数据

仓库不包含以下数据（体积或版权原因）：

| 数据 | 体积 | 获取方式 |
|---|---|---|
| AEF 2024 瓦片 | 约 10.8 GB | 见 `data/README.md`，从 Source Cooperative 下载 |
| AEF 空间索引 | 78 MB | `https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet` |
| Esri 标注影像 | 288 MB | 受服务条款约束；标注结果已入库，影像需自行按窗位置下载 |
| 训练数据集 npz | 251 MB | 运行 `scripts/local/07_rebuild_dataset.py` 重建 |

模型权重与制图结果见 [Releases](../../releases) 页面的 `AEFUNet-EX4-v12-aligned.zip`（511 MB，含 `best.pth`、概率图、条带缓存）。

## 复现步骤

**1. 环境**

```bash
conda create -n aef-unet python=3.11 -y
conda activate aef-unet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install rasterio geopandas scikit-learn opencv-python tqdm pyyaml pandas pyarrow matplotlib
```

**2. 数据准备**

按 `data/README.md` 下载 AEF 瓦片，然后：

```bash
python scripts/local/01_select_tiles.py
python scripts/local/02_check_tiles.py
python scripts/local/03_build_aef.py
python scripts/local/04_verify_aef.py
python scripts/local/07_rebuild_dataset.py --domain wuhua --stride 4 --patch-size 32
```

**3. 训练**

```bash
cd scripts/AEF-U-NET
python train_aef.py --epochs 120 --depth 3 --base-channels 64 \
    --block-dropout 0.25 --input-dropout 0.15 --patience 30 --tag my_run
```

**4. 推理与制图**

```bash
python predict.py --run my_run --mode viz
python predict_tiled.py --run my_run --domain wuhua --patch 32 --stride 32
```

**5. 跨域迁移（第二轮）**

```bash
# 云龙数据集必须用 --year 2024，与零样本推理读的 VRT 同源
python scripts/local/07_rebuild_dataset.py \
    --domain yunlong --year 2024 \
    --patch-size 32 --stride 4 --out-dir data/dataset/aef

cd scripts/AEF-U-NET
python predict_cross_domain.py --run v12_aligned     # 零样本基线
python finetune_fewshot.py --sizes 5 10 15 20 --resume
python eval_bidirectional.py --sizes 5 --repeats 3
```

`finetune_fewshot.py` 启动时会自动核对 npz 与 VRT 是否逐像素一致，不一致直接报错——训练与推理读不同数据源会让跨域指标失去意义。

**6. 全区制图（第三轮）**

```bash
cd scripts/AEF-U-NET

# 微调权重（--save-weights 才会写出 best.pth）
python finetune_fewshot.py --sizes 5 --repeats 1 --tag n5_map \
    --save-weights --no-viz

# 全域推理，各约 25 分钟（16 条带，中断后重跑会跳过已完成条带）
python predict_tiled.py --run v12_aligned --domain yunlong --rows 512 \
    --out-name yunlong_zero
python predict_tiled.py --run v12_aligned --domain yunlong --rows 512 \
    --weights outputs/v12_aligned/fewshot/n5_n5_map/best.pth \
    --out-name yunlong_ft_n5_test

# 按行政边界裁剪 + 对比图
python map_yunlong_fewshot.py
```

`--out-name` 决定输出文件名前缀，缺省为域名；不指定会覆盖既有制图结果。概率图约 73–86 MB，按 `.gitignore` 不入库，可由 `_tiles/` 条带缓存重新合并。

**7. 抽样验证（第四轮）**

```bash
cd scripts/AEF-U-NET

# 抽样 + 下载 600 张 320 m 切片 + 生成判读页（约 25 分钟）
python build_verify_web.py

# 打开 outputs/v12_aligned/verify/index.html，逐点判 1/0/2
# 判完点「导出答案」得到 answers.csv

# 算指标（Wilson 区间、面积换算、边缘效应）
python eval_verify.py --answers outputs/v12_aligned/verify/answers.csv
```

`build_verify_web.py --dry-run` 只抽样看统计；`--resume` 补缺失切片；`--embed` 生成单文件 HTML（约 30 MB）；`--scope cover30` 切换到与训练标签一致的严格口径。切片与瓦片缓存是 Esri 影像副本，按 `.gitignore` 不入库；点清单与判读答案入库，可复现全部结论。

## 数据集与标注

- **标注影像**：Esri World Imagery 当前底图，z18（约 0.49 m/像元），每窗 320 m 见方
- **标注工具**：labelme 5.11.4 + SAM2（osam 0.9.0），环境搭建见 `docs/labelme_SAM环境说明.md`
- **标注规则**：永久性有顶房屋计入；在建工地、温室大棚、围墙、雨棚、桥面、烟囱不计入
- **标注量**：五华区 48 个窗，其中 30 个含建筑，共 382 个建筑多边形

**时相说明**：Esri 当前底图拍摄于 2022-12 至 2025-06，AEF 为 2024 年度合成，存在 1–2 年时差。无法确认 2024 年存在的地物标为忽略。

## 已知限制

1. **验证集仅 3 个空间块**，指标方差较大（换一个块 IoU 可能差 0.05）。
2. **训练样本偏少**：30 个窗、约 500 栋建筑。17 M 参数的模型需强正则（dropout 0.25、weight decay 1e-3）。
3. **10 m 分辨率约束**：一栋 60 m² 住宅仅占 0.6 个像元，相邻建筑在栅格上必然粘连。
4. **中后期过拟合**：v12_aligned 第 22 轮最优（val IoU 0.306），第 42 轮跌至 0.129。最优权重按验证 IoU 保存。
5. **注意事项**：AEF数据为区域级地表潜在表征，对于连续变化的地表有天然的优势，而对于独栋建筑则失去了优势，如果复现出来的结果的交并比在0.3以上均属正常情况。

## 引用

```bibtex
@misc{aef2024,
  title  = {AlphaEarth Foundations Satellite Embedding V1 Annual},
  author = {Taylor Geospatial Institute},
  year   = {2024},
  note   = {Source Cooperative, \url{https://source.coop/tge-labs/aef}}
}
```

AEF 数据来自 Google AlphaEarth Foundations，经 Taylor Geospatial Institute 镜像托管。

## 许可

代码采用 MIT 许可。数据受各自来源条款约束，详见 `data/README.md`。
