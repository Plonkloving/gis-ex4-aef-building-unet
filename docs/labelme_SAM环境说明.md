# labelme + SAM2 标注环境说明

独立 conda 环境，**不污染** `E:\PyNumpyLearning`（那里有 mmcv 1.3.10 / mmsegmentation 0.13.0 / Change-Agent，对 numpy、opencv 版本敏感）。

## 一、怎么启动

双击项目根目录的 `start_labelme.bat`，或命令行：

```bat
start_labelme.bat wuhua
start_labelme.bat yunlong
```

脚本会自动设置代理（osam 首次下载权重需走 GitHub）并打开对应目录。

## 二、环境组成

| 项 | 版本 | 说明 |
|---|---|---|
| Python | 3.11.18 | 避开 3.14 的 wheel 缺失问题 |
| labelme | 5.11.4 | 5.x 起才有 SAM；7.x 会引入 PySide6 并改动更多依赖 |
| osam | 0.9.0 | labelme 5.11.4 的 SAM 后端。**必须这个版本区间** |
| onnxruntime-gpu | 1.22.0 | 提供 CUDA 执行 |
| cuDNN | **9.5.1.17** | 不可用 9.29，会 CUDNN_BACKEND_API_FAILED |
| CUDA runtime / cuBLAS / cuFFT | 12.9 / 12.9 / 11.4 | 从 PyPI 的 nvidia-* 包安装 |

环境路径：`C:\Users\q7894\.conda\envs\labelme-sam`

## 三、踩过的坑（记录备查）

### 1. osam 版本必须匹配

`pip install labelme` 会装 osam 0.12.1，但 labelme 5.11.4 调用 `osam.apis`，而 **0.12.x 已移除该模块**，启动 SAM 时报：

```
AttributeError: module 'osam' has no attribute 'apis'
```

实测 0.3.1 / 0.5.0 / 0.7.0 / 0.9.0 都有 `apis`；0.11.9 / 0.12.1 没有。**锁定 0.9.0**。

### 2. onnxruntime CPU 与 GPU 版不能共存

`pip install onnxruntime-gpu` 之后若还装着 `onnxruntime`，两者共享同名 DLL，卸载其一会把另一个的库删掉，表现为：

```
AttributeError: module 'onnxruntime' has no attribute '__version__'
```

处理：先 `pip uninstall onnxruntime`，再 `pip install --force-reinstall onnxruntime-gpu==1.22.0`。

### 3. CUDA DLL 需显式注册

onnxruntime 只认 PATH 上的 DLL，而 nvidia-* 包的 DLL 在 `site-packages/nvidia/*/bin` 下。已在 site-packages 根目录放 `sitecustomize.py`，Python 启动时自动注册以下目录：

```
nvidia/cuda_runtime/bin
nvidia/cublas/bin
nvidia/cudnn/bin
nvidia/cuda_nvrtc/bin
nvidia/cufft/bin
nvidia/nvjitlink/bin
```

缺 `cufft64_11.dll` 时会报 `Error loading onnxruntime_providers_cuda.dll`，补 `nvidia-cufft-cu12` 即可。

### 4. 首次推理慢是正常现象

CUDA kernel 预热只在第一次发生：

| 阶段 | 首次 | 稳态 |
|---|---|---|
| 模型加载 | 4–15 s | — |
| 图像编码 encode | 2.6–3.1 s | 2.6 s |
| 点提示生成掩膜 | **47 s** | **0.025 s** |

所以第一次点下去等待久，不要以为卡死。之后每次点选约 25 毫秒。

### 5. `.labelmerc` 配置版本错配

启动时报：

```
Unexpected key in config: instance_label_auto_increment
```

原因是 `~/.labelmerc` 由 labelme 6.x/7.x 写过，含 5.11.4 不认识的字段。同时它缺少 5.11.4 必需的 `ai`、`canvas`、`shape` 等段，会导致 SAM 面板不可用。

处理：以 5.11.4 的 `default_config.yaml` 为骨架重建，只保留用户显式设置且两版都存在的键。

```python
import yaml, shutil, datetime
up = r'C:\Users\q7894\.labelmerc'
dp = r'C:\Users\q7894\.conda\envs\labelme-sam\Lib\site-packages\labelme\config\default_config.yaml'
u = yaml.safe_load(open(up, encoding='utf-8'))
d = yaml.safe_load(open(dp, encoding='utf-8'))
shutil.copy(up, up + '.bak-' + datetime.datetime.now().strftime('%Y%m%d%H%M%S'))
for k in [k for k in u if k in d]:
    d[k] = u[k]
yaml.safe_dump(d, open(up, 'w', encoding='utf-8'), allow_unicode=True, sort_keys=True)
```

重建后 `ai` 段应为 `{'default': 'Sam2 (balanced)'}`。

### 6. cuDNN 版本过新导致 SAM 崩溃（关键）

guDNN 9.29 会报：

```
EP Error: [ONNXRuntimeError] : 11 : EP_FAIL
Non-zero status code returned while running Conv node
Status Message: Failed to initialize CUDNN Frontend
CUDNN_FE failure 11: CUDNN_BACKEND_API_FAILED
```

点选时 SAM 完全不出掩膜。降到 **9.5.1.17** 后正常：

```bat
pip install --no-cache-dir nvidia-cudnn-cu12==9.5.1.17
```

注意：这个错误**只在 labelme GUI 里出现**，手写 osam 脚本可能不触发，容易误判为"已可用"。验证必须在 labelme 内实际点一次。

## 四、SAM 在 labelme 里的用法

1. 打开影像后，在右侧面板找到 AI / SAM 相关入口
2. 模型选 `sam2:latest`（首次自动下载，约 20 MB 预处理模型 + 主干）
3. **在建筑内部点一下** → 自动生成该建筑的掩膜
4. 不满意就再点一下（正点）或按住 Ctrl 点（负点）修正
5. 确认后转为多边形，标签填 **`building`**

### 建筑标注建议

- **一栋楼一次点击**，不要一次框一片——目标检测式分割对建筑轮廓更准
- 密集城中村：点屋顶中心，SAM 通常能分出单栋；若粘连，用负点把邻楼排除
- SAM 生成的掩膜偏"视觉边界"，转多边形后建议开启顶点简化（约 1–2 px）
- 屋顶有光伏板、设备间时，SAM 可能只框住部分；此时手工补全为一个多边形

## 五、验证命令

```bat
C:\Users\q7894\.conda\envs\labelme-sam\python.exe -c "import labelme,osam,onnxruntime as ort; print(labelme.__version__, ort.get_available_providers())"
```

期望输出包含 `CUDAExecutionProvider`（若退化为只有 CPU，检查第三节第 3 条）。

## 六、对原有环境的影响

**无。** labelme 装在独立环境中，`E:\PyNumpyLearning` 的 mmcv / mmsegmentation / Change-Agent 未做任何改动。

如需回滚，直接 `conda env remove -n labelme-sam`，再删除 `start_labelme.bat` 即可，不留残余。
