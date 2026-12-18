"""Export Apple OCR PyTorch modules into self-contained Mobile ONNX packages (FP32, FP16, INT8) + Vocabs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic
from onnxruntime.transformers import float16

from .espresso_converter import EspressoCRNNModule
from .mil_converter import MILGraphModule


DEFAULT_SYSTEM_RESOURCES = "/System/Library/PrivateFrameworks/TextRecognition.framework/Resources"


@dataclass
class ModelSpec:
    key: str
    bundle_name: str
    kind: str  # "mil_td" | "mil_seq" | "espresso_seq"
    vocab_name: str | None
    core_mobile: bool
    description: str


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec(
        key="detector",
        bundle_name="cr_td_model_v3_e5.mlmodelc.bundle",
        kind="mil_td",
        vocab_name=None,
        core_mobile=True,
        description="CRAFT-v3 text detector + script & orientation heatmaps",
    ),
    ModelSpec(
        key="rec_cj",
        bundle_name="cr_tr_model_cj_v3.mlmodelc.bundle",
        kind="espresso_seq",
        vocab_name="vocab_cj",
        core_mobile=True,
        description="Chinese (Simplified/Traditional) + Japanese + English/ASCII 21,677-class recognizer",
    ),
    ModelSpec(
        key="rec_latin",
        bundle_name="cr_tr_model_latincyrillic_v3_e5.mlmodelc.bundle",
        kind="mil_seq",
        vocab_name="vocab_latin",
        core_mobile=True,
        description="High-precision English + European Latin + Cyrillic 439-class AFT-Transformer recognizer",
    ),
    ModelSpec(
        key="orientation",
        bundle_name="cr_orientation_model_v1_e5.mlmodelc.bundle",
        kind="mil_seq",
        vocab_name="vocab_orientation",
        core_mobile=True,
        description="180-degree upside-down text line orientation classifier",
    ),
    ModelSpec(
        key="rec_korean",
        bundle_name="cr_tr_model_korean_v3.mlmodelc.bundle",
        kind="espresso_seq",
        vocab_name="vocab_korean",
        core_mobile=False,
        description="Korean + ASCII 11,435-class CRNN recognizer",
    ),
    ModelSpec(
        key="rec_arabic",
        bundle_name="cr_tr_model_arabic_v3_e5.mlmodelc.bundle",
        kind="mil_seq",
        vocab_name="vocab_arabic",
        core_mobile=False,
        description="Arabic 240-class AFT-Transformer recognizer",
    ),
    ModelSpec(
        key="rec_devanagari",
        bundle_name="cr_tr_model_devanagari_v3_e5.mlmodelc.bundle",
        kind="mil_seq",
        vocab_name="vocab_devanagari",
        core_mobile=False,
        description="Devanagari 264-class AFT-Transformer recognizer",
    ),
    ModelSpec(
        key="rec_thai",
        bundle_name="cr_tr_model_thai_v3.mlmodelc.bundle",
        kind="espresso_seq",
        vocab_name="vocab_thai",
        core_mobile=False,
        description="Thai 227-class CRNN recognizer",
    ),
]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def export_codemap(bundle_dir: str, out_vocabs_dir: str, vocab_name: str) -> dict[str, Any]:
    codemap_path = os.path.join(bundle_dir, "codemap.bin")
    lines = open(codemap_path, "r", encoding="utf-8").read().splitlines()
    codepoints = [int(x.strip()) for x in lines if x.strip()]
    blank_index = len(codepoints) - 1

    chars: list[str] = []
    for i, cp in enumerate(codepoints):
        if i == blank_index or cp == 0xFFFE:
            chars.append("")
        elif cp == 0x2000:
            chars.append(" ")
        elif 0xE000 <= cp <= 0xF8FF:
            # Private-use placeholder tokens mapped to empty string
            chars.append("")
        else:
            chars.append(chr(cp))

    vocab_json = {
        "name": vocab_name,
        "num_classes": len(codepoints),
        "blank_index": blank_index,
        "codepoints": codepoints,
        "chars": chars,
    }
    json_path = os.path.join(out_vocabs_dir, f"{vocab_name}.json")
    txt_path = os.path.join(out_vocabs_dir, f"{vocab_name}.txt")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(vocab_json, f, ensure_ascii=False, separators=(",", ":"))
    with open(txt_path, "w", encoding="utf-8") as f:
        for cp, ch in zip(codepoints, chars):
            f.write(f"{cp}\t{ch}\n")

    return {
        "name": vocab_name,
        "num_classes": len(codepoints),
        "blank_index": blank_index,
        "json_file": f"vocabs/{vocab_name}.json",
        "txt_file": f"vocabs/{vocab_name}.txt",
    }


def _find_1d_conv_nodes(onnx_model: onnx.ModelProto) -> list[str]:
    excluded: list[str] = []
    for node in onnx_model.graph.node:
        if node.op_type == "Conv":
            for attr in node.attribute:
                if attr.name == "kernel_shape" and len(attr.ints) == 1:
                    excluded.append(node.name)
    return excluded


def export_all_models(
    out_dir: str,
    resources_dir: str = DEFAULT_SYSTEM_RESOURCES,
    include_extra_langs: bool = True,
) -> dict[str, Any]:
    fp32_dir = os.path.join(out_dir, "onnx_fp32")
    fp16_dir = os.path.join(out_dir, "onnx_fp16")
    int8_dir = os.path.join(out_dir, "onnx_int8")
    vocabs_dir = os.path.join(out_dir, "vocabs")
    for d in (fp32_dir, fp16_dir, int8_dir, vocabs_dir):
        os.makedirs(d, exist_ok=True)

    manifest: dict[str, Any] = {
        "format_version": "1.0",
        "source": "macOS TextRecognition.framework (VNRecognizeTextRequestRevision3)",
        "opset_version": 17,
        "recommended_mobile_tier": "onnx_fp16",
        "ultra_light_mobile_tier": "onnx_int8",
        "preprocessing": {
            "detector": {
                "input_name": "img_input",
                "dtype": "float32",
                "color_order": "RGB",
                "value_range": "[0.0, 255.0]",
                "note": "ImageNet mean/std normalization is baked inside detector.onnx; pass raw float32 RGB [B, 3, H, W] where H, W are multiples of 32.",
            },
            "recognizers": {
                "input_name": "img_input",
                "dtype": "float32",
                "color_order": "Grayscale",
                "height": 32,
                "value_range": "[0.0, 1.0] (inverted: white background -> 0.0, dark text -> 1.0, zero right-padded)",
                "width_multiple": 16,
            },
        },
        "script_channel_map": {
            "0": "background",
            "1": "unknown",
            "2": "latin_cyrillic",
            "3": "cj",
            "4": "korean",
            "5": "thai",
            "6": "arabic",
            "7": "devanagari",
            "8": "symbols",
        },
        "models": {},
        "vocabs": {},
    }

    specs = [s for s in MODEL_SPECS if s.core_mobile or include_extra_langs]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for spec in specs:
            bundle_path = os.path.join(resources_dir, spec.bundle_name)
            if not os.path.exists(bundle_path):
                continue

            print(f"[1/4] Converting {spec.key} ({spec.bundle_name}) -> PyTorch...")
            if spec.kind == "mil_td":
                mod: torch.nn.Module = MILGraphModule(bundle_path, rgb_input=True, return_tuple=True).eval()
                dummy = torch.zeros(1, 3, 480, 480, dtype=torch.float32)
                output_names = list(mod.ret_names)  # type: ignore[attr-defined]
                dynamic_axes = {
                    "img_input": {0: "batch", 2: "height", 3: "width"},
                    **{n: {0: "batch", 2: f"{n}_h", 3: f"{n}_w"} for n in output_names},
                }
            elif spec.kind == "mil_seq":
                mod = MILGraphModule(bundle_path, dynamic_batch_from=4, max_pe_len=1024).eval()
                dummy = torch.zeros(1, 1, 32, 160, dtype=torch.float32)
                output_names = ["probs"]
                dynamic_axes = {"img_input": {0: "batch", 3: "width"}, "probs": {0: "batch", 1: "seq_len"}}
            elif spec.kind == "espresso_seq":
                mod = EspressoCRNNModule(bundle_path).eval()
                dummy = torch.zeros(1, 1, 32, 160, dtype=torch.float32)
                output_names = ["probs"]
                dynamic_axes = {"img_input": {0: "batch", 3: "width"}, "probs": {0: "batch", 1: "seq_len"}}
            else:
                raise ValueError(spec.kind)

            if spec.vocab_name is not None:
                vinfo = export_codemap(bundle_path, vocabs_dir, spec.vocab_name)
                manifest["vocabs"][spec.vocab_name] = vinfo

            fp32_path = os.path.join(fp32_dir, f"{spec.key}.onnx")
            fp16_path = os.path.join(fp16_dir, f"{spec.key}.onnx")
            int8_path = os.path.join(int8_dir, f"{spec.key}.onnx")

            print(f"[2/4] Exporting {spec.key}.onnx (FP32)...")
            torch.onnx.export(
                mod,
                (dummy,),
                fp32_path,
                input_names=["img_input"],
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                opset_version=17,
                dynamo=False,
            )
            # Ensure single self-contained ONNX file
            onnx_fp32 = onnx.load(fp32_path)
            onnx.save_model(onnx_fp32, fp32_path, save_as_external_data=False)

            print(f"[3/4] Converting {spec.key}.onnx -> FP16 (keep_io_types=True)...")
            onnx_fp16 = float16.convert_float_to_float16(onnx.load(fp32_path), keep_io_types=True)
            onnx.save_model(onnx_fp16, fp16_path, save_as_external_data=False)

            print(f"[4/4] Quantizing {spec.key}.onnx -> INT8...")
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tf:
                prep_path = tf.name
            try:
                quant_pre_process(fp32_path, prep_path, skip_symbolic_shape=True)
                prep_proto = onnx.load(prep_path)
                if spec.kind == "mil_seq":
                    # Exclude 1D Conv nodes inside AFT-Local attention (post-exp(K) dynamic range)
                    excl = _find_1d_conv_nodes(prep_proto)
                    quantize_dynamic(
                        prep_path,
                        int8_path,
                        op_types_to_quantize=["MatMul", "Gemm", "Conv"],
                        nodes_to_exclude=excl,
                        per_channel=True,
                        weight_type=QuantType.QUInt8,
                    )
                else:
                    quantize_dynamic(
                        prep_path,
                        int8_path,
                        per_channel=True,
                        weight_type=QuantType.QUInt8,
                    )
            finally:
                if os.path.exists(prep_path):
                    os.remove(prep_path)

            # Verify numerical parity across FP32, FP16, and INT8 in ONNX Runtime!
            rng = np.random.RandomState(42)
            if spec.kind == "mil_td":
                # Create structured dark bars on white background so region & link heatmaps are active
                test_in = np.full((1, 3, 480, 480), 255.0, dtype=np.float32)
                for row_y in (60, 160, 260):
                    for col_x in range(40, 360, 22):
                        test_in[:, :, row_y : row_y + 20, col_x : col_x + 14] = rng.uniform(0.0, 40.0, (1, 3, 20, 14))
                cmp_idx = output_names.index("region_score") if "region_score" in output_names else 0
            else:
                test_in = rng.uniform(0.0, 1.0, (2, 1, 32, 224)).astype(np.float32)
                cmp_idx = 0

            with torch.no_grad():
                pt_out = mod(torch.from_numpy(test_in))
                pt_arr = pt_out[cmp_idx].numpy() if isinstance(pt_out, tuple) else pt_out.numpy()

            sess32 = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
            sess16 = ort.InferenceSession(fp16_path, providers=["CPUExecutionProvider"])
            sess8 = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])

            o32 = sess32.run(None, {"img_input": test_in})[cmp_idx]
            o16 = sess16.run(None, {"img_input": test_in})[cmp_idx]
            o8 = sess8.run(None, {"img_input": test_in})[cmp_idx]

            diff32 = float(np.abs(pt_arr - o32).max())
            diff16 = float(np.abs(o32 - o16).max())
            cos8 = float(
                np.dot(o32.ravel(), o8.ravel())
                / (np.linalg.norm(o32.ravel()) * np.linalg.norm(o8.ravel()) + 1e-12)
            )

            manifest["models"][spec.key] = {
                "description": spec.description,
                "core_mobile": spec.core_mobile,
                "kind": spec.kind,
                "vocab": spec.vocab_name,
                "input_names": ["img_input"],
                "output_names": output_names,
                "verification": {
                    "fp32_vs_pytorch_max_abs_diff": round(diff32, 6),
                    "fp16_vs_fp32_max_abs_diff": round(diff16, 6),
                    "int8_vs_fp32_cosine_similarity": round(cos8, 6),
                },
                "tiers": {
                    tier_name: {
                        "path": f"{tier_name}/{spec.key}.onnx",
                        "size_bytes": os.path.getsize(tpath),
                        "size_mb": round(os.path.getsize(tpath) / (1024 * 1024), 2),
                        "sha256": _sha256(tpath),
                    }
                    for tier_name, tpath in [
                        ("onnx_fp32", fp32_path),
                        ("onnx_fp16", fp16_path),
                        ("onnx_int8", int8_path),
                    ]
                },
            }
            print(
                f"  -> OK {spec.key:14s} | FP32={os.path.getsize(fp32_path)/1e6:5.2f}MB "
                f"FP16={os.path.getsize(fp16_path)/1e6:5.2f}MB INT8={os.path.getsize(int8_path)/1e6:5.2f}MB "
                f"| diff32={diff32:.2e} diff16={diff16:.4f} cos8={cos8:.5f}"
            )

    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return manifest
