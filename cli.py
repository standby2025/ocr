#!/usr/bin/env python3
"""Command-line OCR tool running the extracted Apple Mobile ONNX OCR models."""

from __future__ import annotations

import argparse
import json
import sys
from PIL import Image, ImageDraw

from apple_ocr_mobile import AppleMobileOCREngine


def main():
    parser = argparse.ArgumentParser(description="Run portable Apple Mobile ONNX OCR on an image.")
    parser.add_argument("image", help="Path to input image (PNG/JPG/WEBP)")
    parser.add_argument("--tier", default="fp16", choices=["fp16", "int8", "fp32"], help="Model quantization tier")
    parser.add_argument("--max-det-side", type=int, default=1280, help="Max image side for text detection")
    parser.add_argument("--json", action="store_true", help="Output structured JSON with bboxes & confidences")
    parser.add_argument("--vis", default=None, help="Optional path to save bounding-box visualization image")
    args = parser.parse_args()

    engine = AppleMobileOCREngine(tier=args.tier, max_det_side=args.max_det_side)
    res = engine.recognize(args.image)

    if args.vis:
        vis_img = Image.open(args.image).convert("RGB")
        draw = ImageDraw.Draw(vis_img)
        for line in res.lines:
            pts = [tuple(p) for p in line.polygon]
            draw.polygon(pts, outline=(0, 200, 80), width=2)
        vis_img.save(args.vis)

    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(res.text)
        print(
            f"\n[{len(res.lines)} lines | tier={args.tier} | "
            f"det={res.timings_ms['detect_ms']:.1f}ms, rec={res.timings_ms['recognize_ms']:.1f}ms, "
            f"total={res.timings_ms['total_ms']:.1f}ms]",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
