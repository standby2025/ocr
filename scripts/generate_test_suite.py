#!/usr/bin/env python3
"""Generate an 8-scenario realistic OCR test suite with exact ground-truth lines."""

from __future__ import annotations

import json
import os
from PIL import Image, ImageDraw, ImageFont


def _font(path: str, size: int):
    return ImageFont.truetype(path, size)


def generate_suite(out_dir: str) -> list[dict]:
    os.makedirs(out_dir, exist_ok=True)
    f_cj = "/System/Library/Fonts/STHeiti Medium.ttc"
    f_en = "/System/Library/Fonts/Helvetica.ttc"
    f_mono = "/System/Library/Fonts/Menlo.ttc"
    f_kr = "/System/Library/Fonts/AppleSDGothicNeo.ttc"

    manifest = []

    # 1. macOS / iOS Mixed UI Dialog
    im1 = Image.new("RGB", (920, 420), (246, 247, 250))
    d1 = ImageDraw.Draw(im1)
    d1.rounded_rectangle([24, 24, 896, 396], radius=14, fill=(255, 255, 255), outline=(218, 220, 228), width=2)
    gt1 = [
        "系统设置 - 离线视觉模型同步",
        "模型路径: /Models/onnx_fp16/rec_cj.onnx",
        "当前版本: v3.0.1 (Build 26A428) 硬件加速已就绪",
        "API Endpoint: https://api.local.device:8443/v1/ocr",
        "提示：断网环境下依然保持毫秒级中英混排识别能力。",
    ]
    ys1 = [52, 118, 175, 232, 305]
    fonts1 = [_font(f_cj, 26), _font(f_cj, 19), _font(f_cj, 19), _font(f_en, 19), _font(f_cj, 18)]
    colors1 = [(20, 20, 25), (45, 50, 60), (45, 50, 60), (30, 95, 195), (90, 95, 105)]
    for t, y, fn, col in zip(gt1, ys1, fonts1, colors1):
        d1.text((52, y), t, fill=col, font=fn)
    p1 = os.path.join(out_dir, "01_macos_ui_mixed.png")
    im1.save(p1)
    manifest.append({"id": "01_macos_ui_mixed", "image": p1, "gt_lines": gt1})

    # 2. Dark Mode Code & Terminal
    im2 = Image.new("RGB", (960, 380), (20, 22, 28))
    d2 = ImageDraw.Draw(im2)
    gt2 = [
        "$ ./gradlew :app:assembleRelease --no-daemon",
        "import ai.onnxruntime.OrtEnvironment;",
        "val session = env.createSession(\"rec_cj.onnx\", opts)",
        "// 推理耗时: 24.8ms | 内存占用: 31.2MB",
        "assert(result.confidence >= 0.95f)",
    ]
    cols2 = [(130, 225, 155), (195, 155, 255), (230, 232, 240), (145, 155, 175), (110, 195, 255)]
    for idx, (t, col) in enumerate(zip(gt2, cols2)):
        fn = _font(f_cj, 18) if "推理" in t else _font(f_mono, 17)
        d2.text((40, 38 + idx * 62), t, fill=col, font=fn)
    p2 = os.path.join(out_dir, "02_dark_mode_code.png")
    im2.save(p2)
    manifest.append({"id": "02_dark_mode_code", "image": p2, "gt_lines": gt2})

    # 3. E-commerce Receipt / Invoice
    im3 = Image.new("RGB", (800, 440), (255, 255, 255))
    d3 = ImageDraw.Draw(im3)
    gt3 = [
        "电子普通发票 (测试样例)",
        "发票代码: 044032600110",
        "交易日期: 2026-12-05 01:30:00",
        "商品名称: Apple Neural Engine 移动端开发套件",
        "价税合计: ¥2,499.00 (税率 6%)",
    ]
    for idx, t in enumerate(gt3):
        fn = _font(f_cj, 24 if idx == 0 else 19)
        d3.text((48, 36 + idx * 74), t, fill=(25, 25, 25), font=fn)
    p3 = os.path.join(out_dir, "03_receipt_invoice.png")
    im3.save(p3)
    manifest.append({"id": "03_receipt_invoice", "image": p3, "gt_lines": gt3})

    # 4. Multilingual CJK + Korean + English
    im4 = Image.new("RGB", (960, 380), (255, 255, 255))
    d4 = ImageDraw.Draw(im4)
    gt4 = [
        "简体中文：本地光学字符识别支持超两万汉字词表。",
        "繁體中文：無需網路連線即可高速辨識螢幕截圖內容。",
        "日本語：ひらがな・カタカナ・漢字を高精度に認識します。",
        "한국어: 모바일 기기에서 빠르고 정확한 텍스트 인식을 지원합니다.",
        "English: Cross-platform mobile inference with ONNX Runtime.",
    ]
    for idx, t in enumerate(gt4):
        fn = _font(f_kr, 19) if idx == 3 else (_font(f_en, 19) if idx == 4 else _font(f_cj, 19))
        d4.text((40, 36 + idx * 64), t, fill=(20, 20, 24), font=fn)
    p4 = os.path.join(out_dir, "04_multilingual_cjk_kr.png")
    im4.save(p4)
    manifest.append({"id": "04_multilingual_cjk_kr", "image": p4, "gt_lines": gt4})

    # 5. Small Dense UI Font (13px-14px)
    im5 = Image.new("RGB", (760, 300), (252, 252, 254))
    d5 = ImageDraw.Draw(im5)
    gt5 = [
        "1. 微小字号密集文本测试：字高仅 13px 的屏幕聊天记录与文档摘要。",
        "2. Batch dynamic width bucketing reduces padding overhead by 62%.",
        "3. 支持标点符号：2026年12月5日，星期六 (100% Local Offline)！",
        "4. Memory footprint: Detector 5.7MB + CJ Recognizer 4.8MB = 10.5MB.",
    ]
    for idx, t in enumerate(gt5):
        fn = _font(f_cj, 14)
        d5.text((28, 32 + idx * 58), t, fill=(35, 38, 44), font=fn)
    p5 = os.path.join(out_dir, "05_tiny_dense_font.png")
    im5.save(p5)
    manifest.append({"id": "05_tiny_dense_font", "image": p5, "gt_lines": gt5})

    # 6. Low-Contrast UI Subtitles & Badges
    im6 = Image.new("RGB", (820, 280), (242, 243, 246))
    d6 = ImageDraw.Draw(im6)
    gt6 = [
        "灰色次要说明文字 Secondary Muted Hint 98.4%",
        "Disabled Button State 禁用按钮状态 #A8ACB5",
        "Watermark Preview 浅色低对比度预览文本 2026",
    ]
    cols6 = [(150, 154, 164), (160, 164, 174), (168, 172, 180)]
    for idx, (t, col) in enumerate(zip(gt6, cols6)):
        d6.text((36, 40 + idx * 72), t, fill=col, font=_font(f_cj, 19))
    p6 = os.path.join(out_dir, "06_low_contrast_ui.png")
    im6.save(p6)
    manifest.append({"id": "06_low_contrast_ui", "image": p6, "gt_lines": gt6})

    # 7. Rotated / Tilted Text Lines (-10 deg and +12 deg)
    im7 = Image.new("RGB", (860, 420), (255, 255, 255))
    gt7 = [
        "倾斜排版角度校正测试 Tilted OCR 2026",
        "Perspective Quad Rectification Works!",
    ]
    patch_a = Image.new("RGBA", (620, 56), (255, 255, 255, 0))
    ImageDraw.Draw(patch_a).text((16, 12), gt7[0], fill=(20, 20, 25, 255), font=_font(f_cj, 22))
    rot_a = patch_a.rotate(9, expand=True, resample=Image.Resampling.BICUBIC)
    im7.paste(rot_a, (60, 50), rot_a)

    patch_b = Image.new("RGBA", (620, 56), (255, 255, 255, 0))
    ImageDraw.Draw(patch_b).text((16, 12), gt7[1], fill=(25, 65, 160, 255), font=_font(f_en, 22))
    rot_b = patch_b.rotate(-8, expand=True, resample=Image.Resampling.BICUBIC)
    im7.paste(rot_b, (80, 220), rot_b)
    p7 = os.path.join(out_dir, "07_rotated_tilted.png")
    im7.save(p7)
    manifest.append({"id": "07_rotated_tilted", "image": p7, "gt_lines": gt7})

    # 8. Mobile Portrait Long Screenshot (720 x 2200)
    im8 = Image.new("RGB", (720, 2200), (248, 249, 252))
    d8 = ImageDraw.Draw(im8)
    gt8 = [
        "手机长截图分段检测测试 (720x2200)",
        "第 1 屏：顶部导航栏通知消息 Notification 09:41",
        "第 2 屏：聊天消息记录 - 今天下午发版 Android SDK",
        "第 3 屏：支持超长滚动截屏重叠切片自动去重合并",
        "第 4 屏：Order Total $128.50 | 配送至北京市海淀区",
        "第 5 屏：底部页脚版权声明 Copyright 2026 Mobile OCR",
    ]
    ys8 = [80, 420, 820, 1240, 1660, 2040]
    for t, y in zip(gt8, ys8):
        d8.rounded_rectangle([32, y - 18, 688, y + 46], radius=10, fill=(255, 255, 255), outline=(225, 228, 235))
        d8.text((52, y), t, fill=(28, 30, 36), font=_font(f_cj, 19))
    p8 = os.path.join(out_dir, "08_mobile_long_screen.png")
    im8.save(p8)
    manifest.append({"id": "08_mobile_long_screen", "image": p8, "gt_lines": gt8})

    with open(os.path.join(out_dir, "suite_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    m = generate_suite(os.path.join(root, "tests", "samples"))
    print(f"Generated {len(m)} test images in tests/samples/")
