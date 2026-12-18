# Apple OCR Mobile — 苹果截图原生 OCR 模型提取与手机端跨平台移植方案

本项目完整逆向解析了 macOS / iOS「实况文本（Live Text）」与系统截图 OCR 背后的私有框架 `TextRecognition.framework`（`VNRecognizeTextRequestRevision3`），将其中的神经网络权重与词表无损提取重建为标准 PyTorch 图，并导出为**可离线移植到 Android、iOS、鸿蒙及跨端 C++ 环境的自包含 ONNX 模型包与零 OpenCV 依赖移动端 SDK**。

---

## 一、提取出的苹果 OCR 核心架构

苹果原生 OCR 并非单一黑盒模型，而是一套针对移动端神经网络处理器（NPU / ANE）与 ARM CPU 高度定制的轻量级级联架构：

1. **多任务文本检测器（`detector.onnx` ← `cr_td_model_v3_e5`）**
   - **架构**：135 层卷积构成的 MobileNetV3 + Squeeze-and-Excitation + FPN 多尺度特征金字塔（CRAFT-v3 改进版），**100% 全卷积结构**，支持任意 32 倍数动态分辨率输入。
   - **7 路输出热力图**：
     - `region_score` `[1, 1, H/2, W/2]`：字符中心高斯响应图；
     - `link_score_horizontal` / `link_score_vertical` `[1, 1, H/2, W/2]`：行级水平与垂直字符亲和力图（原生跨越英文单词空格，同时精准切分多栏 UI 与紧凑行距）；
     - `script_feature` `[1, 9, H/4, W/4]`：像素级语系分类特征（自动区分拉丁/西里尔、中日韩、阿拉伯、天城文/泰文等语系）；
     - `orientation_score` `[1, 9, H/4, W/4]`、`table_score`、`text_type_score`。
2. **中英日混排识别器（`rec_cj.onnx` ← `cr_tr_model_cj_v3`）**
   - **架构**：11 层 8-bit LUT 卷积骨干 + 2 层双向 LSTM（前向与反向特征逐位相加压缩至 128 维）+ **21,677 类全连接 CTC 解码头**。
   - **关键逆向突破**：原 Espresso 模型为适配早期低算力 CPU 采用了 3,916 簇 `hierarchical_inner_product`（Top-32 簇剪枝近似）；本项目从 3,916 个簇的 `scatter_index` 中将 **全部 21,677 个字符的原始 Float32 权重矩阵 `[21677, 128]` 100% 无损重组为标准单算子 `MatMul`**，既消除了簇剪枝误差，又完美兼容所有手机端 GPU / NPU / XNNPACK 推理引擎。
   - **中英混排原理**：词表（`vocab_cj`）同时涵盖简体中文、繁体中文、日文平片假名及 **94 个可打印英文/数字/ASCII 标点字符**，单次前向推理即可无缝识别中英混排截图。
3. **拉丁/西里尔高精识别器（`rec_latin.onnx` ← `cr_tr_model_latincyrillic_v3_e5`）**
   - **架构**：11 层 CNN 骨干 + **4 层 Apple AFT-Local（Attention Free Transformer，13-tap 深度可分离一维卷积局部线性注意力）** + 439 类 CTC 头。复杂度为严格的 $O(T)$ 线性复杂度，代码截图与英文标点识别极度锐利。
   - **量化稳定性处理**：针对 AFT-Local 中 $\exp(\text{clip}(K, -10, 10))$ 后的高动态范围特征，INT8 导出器精准跳过了 1D 深度卷积节点的激活量化，使 INT8 与 FP32 的余弦相似度保持在 **0.99926**。
4. **180° 方向分类器（`orientation.onnx` ← `cr_orientation_model_v1_e5`）与多语种扩展包**
   - 同时完整提取导出了韩语（11,435 类）、阿拉伯语（240 类）、天城文（264 类）和泰语（227 类）识别模型。

---

## 二、模型体积与精度基准报告

### 1. 移动端模型包体积对比

| 部署形态 | 包含模型 | FP32 体积 | FP16 体积（推荐 GPU/NPU） | INT8 体积（推荐手机 CPU） |
| :--- | :--- | :---: | :---: | :---: |
| **极简中英日双模型包** | `detector` + `rec_cj` | 38.4 MB | **19.3 MB** | **10.1 MB** |
| **标准核心四模型包** | `detector` + `rec_cj` + `rec_latin` + `orientation` | 55.2 MB | **27.7 MB** | **16.5 MB** |
| **全语种完整八模型包** | 核心包 + 韩 / 阿 / 印 / 泰 4 语种 | 85.7 MB | **43.9 MB** | **26.9 MB** |

### 2. 与苹果原生 `CoreML.framework` 对齐及 8 场景实测准确率

在 `scripts/verify_alignment.py` 实测中，导出的 ONNX 模型与 macOS 原生 `CoreML.framework` 逐帧 Token 一致率达 **100.00%**，8 类截图场景端到端识别结果如下：

| 测试场景 | 说明 | FP32 准确率 | FP16 准确率 | INT8 准确率 | FP16 vs FP32 一致率 | INT8 耗时 (CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `01_macos_ui_mixed` | 系统设置弹窗（中英路径 + URL） | 98.00% | 98.00% | **99.33%** | 100.00% | 129.3 ms |
| `02_dark_mode_code` | 深色终端与彩色语法高亮代码 | 99.45% | 99.45% | **100.00%** | 100.00% | 112.9 ms |
| `03_receipt_invoice` | 电子发票票据（金额、税率、单号） | 100.00% | **100.00%** | **100.00%** | 100.00% | 103.7 ms |
| `04_multilingual_cjk_kr` | 简中 + 繁中 + 日文 + 韩文 + 英文 | 98.72% | **98.72%** | **98.72%** | 100.00% | 189.9 ms |
| `05_tiny_dense_font` | 13px 微小字号密集排版截图 | 100.00% | **100.00%** | **100.00%** | 100.00% | 101.8 ms |
| `06_low_contrast_ui` | 浅灰低对比度副标题与禁用态按钮 | 100.00% | **100.00%** | **100.00%** | 100.00% | 81.9 ms |
| `07_rotated_tilted` | 正负倾斜旋转文本透视矫正 | 100.00% | **100.00%** | 98.25% | 100.00% | 93.8 ms |
| `08_mobile_long_screen` | 720×2200 手机竖屏滚动长截图切片 | 98.79% | 98.79% | **99.39%** | 100.00% | 408.5 ms |
| **8 场景平均** | — | **99.37%** | **99.37%** | **99.46%** | **100.00%** | **152.7 ms** |

---

## 三、快速开始

### Web 页面识别

在项目目录安装运行依赖并启动服务：

```bash
python3 -m venv .venv-local
.venv-local/bin/pip install numpy pillow opencv-python-headless onnxruntime
.venv-local/bin/python web_server.py
```

打开 <http://127.0.0.1:8000>，选择或拖入图片后点击“开始识别”。页面展示检测框、全文、逐行信息和完整 JSON。按 `Ctrl+C` 停止服务。可用 `--port 其他端口` 或 `--tier fp16` 调整端口和模型档位；默认只监听本机，图片大小限制为 20 MB。

也可以通过接口调用：

```bash
curl -F image=@tests/samples/01_macos_ui_mixed.png http://127.0.0.1:8000/api/ocr
```

### 1. 命令行直接识别图片（Python ONNX Runtime）
```bash
# 使用 16.5MB INT8 极速档识别图片
.venv/bin/python cli.py tests/samples/01_macos_ui_mixed.png --tier int8

# 输出带坐标、语种与置信度的 JSON，并保存可视化检测框图
.venv/bin/python cli.py tests/samples/02_dark_mode_code.png --tier fp16 --json --vis out_boxes.png
```

### 2. Python SDK 调用
```python
from apple_ocr_mobile import AppleMobileOCREngine

engine = AppleMobileOCREngine(tier="int8", max_det_side=960)
result = engine.recognize("tests/samples/01_macos_ui_mixed.png")
print(result.text)
for line in result.lines:
    print(line.script, line.confidence, line.bbox, line.text)
```

### 3. 手机端（Android / iOS / C++17）集成
请查阅 [`mobile/README.md`](./mobile/README.md)：
- **Android Kotlin（免 NDK、免 OpenCV）**：[`mobile/android/src/main/java/com/appleocr/mobile/AppleMobileOcr.kt`](./mobile/android/src/main/java/com/appleocr/mobile/AppleMobileOcr.kt)
- **iOS Swift（跨端一致 ONNX 封装）**：[`mobile/ios/AppleMobileOcr.swift`](./mobile/ios/AppleMobileOcr.swift)
- **C++17 零依赖单头文件引擎 + Android JNI**：[`mobile/cpp/apple_ocr.hpp`](./mobile/cpp/apple_ocr.hpp)、[`mobile/cpp/android_jni.cpp`](./mobile/cpp/android_jni.cpp)

### 4. 一键从本机 macOS 重新提取并转换模型
在任意安装了 macOS 15+ 的设备上运行以下命令即可从系统框架重新提取全部模型与词表：
```bash
.venv/bin/python scripts/extract_and_convert.py --out-dir models
.venv/bin/python scripts/verify_alignment.py
.venv/bin/python tests/test_ocr_pipeline.py
```

---

## 四、目录结构

```text
├── apple_ocr_mobile/           # 核心提取转换器与跨平台推理管线
│   ├── mil_converter.py        # CoreML MIL + 8-bit 块量化 weight.bin -> PyTorch 重建器
│   ├── espresso_converter.py   # Espresso .net + LUT/BiLSTM/HIP 21,677类无损重建器
│   ├── export_mobile.py        # ONNX (FP32 / FP16 / INT8) 导出与 SHA256 校验生成器
│   ├── detector_postprocess.py # CRAFT-v3 连通域、最小旋转矩形、透视变换与长图切片
│   ├── recognizer_decode.py    # 深浅色自适应去背景抗锯齿归一化与动态分桶批量 CTC 解码
│   ├── layout_merger.py        # 多栏 UI 阅读顺序行带排序
│   └── pipeline.py             # 端到端推理引擎 AppleMobileOCREngine
├── models/                     # 已提取转换完成的移动端模型资产
│   ├── onnx_int8/              # INT8 量化模型包（核心包 16.5MB，极简双模型仅 10.1MB）
│   ├── onnx_fp16/              # FP16 半精度无损模型包（核心包 27.7MB）
│   ├── onnx_fp32/              # FP32 基准模型包
│   ├── vocabs/                 # UTF-8 词表 (.json & .txt)
│   ├── manifest.json           # 模型元数据、输入输出规范与校验和
│   └── benchmark_report.json   # CoreML 对齐与 8 场景实测详细报告
├── mobile/                     # 手机端原生移植 SDK
│   ├── android/                # Android Kotlin 零 OpenCV 引擎模块
│   ├── ios/                    # iOS Swift ONNX Runtime 封装
│   ├── cpp/                    # C++17 单头文件跨平台引擎 + CMake + Android JNI
│   └── README.md               # 移动端集成手册
├── scripts/                    # 提取、测试集生成与原生对齐评测脚本
├── tests/                      # 8 场景测试图集与自动化端到端测试套件
└── cli.py                      # 命令行识别工具
```

---

## 五、合规与使用声明

`models/` 下的模型权重提取自本机 macOS 系统框架 `/System/Library/PrivateFrameworks/TextRecognition.framework`，原始模型知识产权归 Apple Inc. 所有。本项目转换工具链与移动端推理代码仅用于本地技术研究、模型结构学习与个人兼容性测试，请勿将提取自 macOS 系统的原始权重直接用于商业分发。
