# 移动端移植接入指南（Android / iOS / C++17 跨端引擎）

本目录提供了将提取转换后的苹果 OCR 模型直接部署到手机端的三套原生实现，**全部零 OpenCV 依赖**，体积轻量、开箱即用：

| 方案 | 目录 | 适用场景 | 外部依赖 |
| :--- | :--- | :--- | :--- |
| **Android 原生 Kotlin SDK** | `mobile/android/` | 标准 Android App（Kotlin / Java） | 仅 `onnxruntime-android`（免 NDK / 免 OpenCV） |
| **iOS 原生 Swift SDK** | `mobile/ios/` | 需要双端完全一致输出或离线固定模型版本的 iOS App | 仅 `onnxruntime-objc` + 系统 `CoreGraphics` |
| **C++17 单头文件引擎 + JNI** | `mobile/cpp/` | Android NDK、鸿蒙 HarmonyOS NAPI、Flutter FFI、嵌入式 Linux | **零编译期外部头文件依赖**（运行时 `dlopen` 绑定 `libonnxruntime`） |

---

## 一、安装包体积档位选择（Asset 裁剪指南）

`rec_cj.onnx` 的 21,677 类词表中**已内置完整的英文大小写字母、数字与常用 ASCII 标点**，因此你可以根据手机 App 对安装包（APK / IPA）体积的敏感度灵活选择以下四种模型组合放入 `assets/apple_ocr/`：

1. **极简中英日双模型包（10.1 MB，强烈推荐对 APK 体积敏感场景）**
   - 文件：`models/onnx_int8/detector.onnx` (5.5 MB) + `models/onnx_int8/rec_cj.onnx` (4.6 MB) + `models/vocabs/vocab_cj.json` / `.txt`
   - 说明：不打包 `rec_latin.onnx` 时，Kotlin / C++ SDK 会自动将所有文本行路由至 `rec_cj.onnx` 识别，单包即可完成中文、英文、数字、日文混合识别。
2. **标准核心 INT8 包（16.5 MB，移动端 CPU 最佳性价比）**
   - 文件：`models/onnx_int8/` 下的 `detector.onnx` + `rec_cj.onnx` + `rec_latin.onnx` + `orientation.onnx` 及对应词表。
   - 效果：8 大测试场景平均字符准确率 **99.46%**，纯英文代码行自动走 439 类 AFT-Transformer 专用识别器。
3. **无损半精度 FP16 包（27.7 MB，适合启用 GPU / XNNPACK FP16 场景）**
   - 文件：`models/onnx_fp16/` 下的核心 4 模型，与 FP32 原模型推理输出 **100.00% 一致**。
4. **多语种扩展包（按需加载）**
   - 韩语 `rec_korean.onnx` (INT8 2.6 MB)、阿拉伯语 `rec_arabic.onnx` (3.2 MB)、天城文 `rec_devanagari.onnx` (3.2 MB)、泰语 `rec_thai.onnx` (1.1 MB)。

---

## 二、Android 接入步骤（纯 Kotlin，5 分钟集成）

### 1. 拷贝模型资源
将选定档位的模型和词表放入主工程 `app/src/main/assets/apple_ocr/`：
```text
app/src/main/assets/apple_ocr/
├── detector.onnx
├── rec_cj.onnx
├── rec_latin.onnx       # 可选（省略即自动进入 10.1MB 极简模式）
├── vocab_cj.json
└── vocab_latin.json     # 可选
```

> **提示**：在 `app/build.gradle.kts` 的 `android { aaptOptions { noCompress += "onnx" } }` 中配置不二次压缩 `.onnx` 可加快首次解压加载。

### 2. 引入依赖与源码
在 `build.gradle.kts` 中加入官方 ONNX Runtime Android 包：
```kotlin
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}
```
将 `mobile/android/src/main/java/com/appleocr/mobile/AppleMobileOcr.kt` 复制到你的工程中。

### 3. 调用识别
```kotlin
val ocr = AppleMobileOcr(
    context = applicationContext,
    assetDir = "apple_ocr",
    useXnnpack = true,   // 启用 ARM NEON / XNNPACK 加速
    maxDetSide = 960
)

val result = ocr.recognize(screenshotBitmap)
Log.i("OCR", "耗时=${result.totalMs}ms, 文本:\n${result.text}")
for (line in result.lines) {
    Log.d("OCR", "[${line.script}] (${line.confidence}) ${line.bbox} -> ${line.text}")
}
```

---

## 三、iOS 接入步骤（Swift）

> **说明**：如果你的 App 仅运行在 iOS 16+ 且无需与 Android 严格锁定同一模型版本，iOS 系统自带的 `VNRecognizeTextRequest` 已内置同一套底层权重；若你需要**双端 100% 一致性**或**自定义热更新模型**，可使用 `mobile/ios/AppleMobileOcr.swift`：

1. 通过 SwiftPM 或 CocoaPods 引入 `onnxruntime-objc`。
2. 将 `detector.onnx`、`rec_cj.onnx`、`rec_latin.onnx`、`vocab_cj.json`、`vocab_latin.json` 加入 Xcode Bundle Resources。
3. 调用：
```swift
let ocr = try AppleMobileOcr(bundleResourceDir: Bundle.main.resourceURL!, maxDetSide: 960)
let result = try ocr.recognize(cgImage: image.cgImage!)
print(result.text)
```

---

## 四、C++17 原生跨平台引擎（Android NDK / 鸿蒙 / Flutter FFI）

`mobile/cpp/apple_ocr.hpp` 为**单头文件零依赖实现**，无需在编译环境安装 ONNX Runtime C++ SDK 头文件，只需在运行时提供对应平台的动态库（Android `libonnxruntime.so` / iOS & macOS `libonnxruntime.dylib`）：

```bash
# 本地编译与验证示例（macOS / Linux）
cmake -S mobile/cpp -B build_cpp
cmake --build build_cpp
./build_cpp/apple_ocr_cpp tests/samples/01_macos_ui_mixed.png models/onnx_int8 models/vocabs /path/to/libonnxruntime.dylib
```

Android NDK JNI 封装已在 `mobile/cpp/android_jni.cpp` 中提供，可直接挂接至 `CMakeLists.txt` 编译为 `libapple_ocr_jni.so` 供 Kotlin `NativeOcrBridge` 调用。
