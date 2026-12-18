#!/usr/bin/env python3
"""One-click CLI to extract Apple macOS OCR models and export mobile ONNX bundles."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apple_ocr_mobile.export_mobile import DEFAULT_SYSTEM_RESOURCES, export_all_models


def main():
    parser = argparse.ArgumentParser(description="Extract Apple macOS OCR models to Mobile ONNX packages.")
    parser.add_argument(
        "--resources-dir",
        default=DEFAULT_SYSTEM_RESOURCES,
        help="Path to macOS TextRecognition.framework/Resources directory",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"),
        help="Output directory for exported ONNX models and vocabularies",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Only export core mobile models (detector, rec_cj, rec_latin, orientation)",
    )
    args = parser.parse_args()

    manifest = export_all_models(
        out_dir=args.out_dir,
        resources_dir=args.resources_dir,
        include_extra_langs=not args.core_only,
    )

    core_fp16 = sum(
        m["tiers"]["onnx_fp16"]["size_mb"] for m in manifest["models"].values() if m["core_mobile"]
    )
    core_int8 = sum(
        m["tiers"]["onnx_int8"]["size_mb"] for m in manifest["models"].values() if m["core_mobile"]
    )
    print("\n=== Export Complete ===")
    print(f"Exported {len(manifest['models'])} models to: {args.out_dir}")
    print(f"Core Mobile Bundle (Detector + CJ + Latin + Orientation):")
    print(f"  - FP16 tier: {core_fp16:.2f} MB")
    print(f"  - INT8 tier: {core_int8:.2f} MB")


if __name__ == "__main__":
    main()
