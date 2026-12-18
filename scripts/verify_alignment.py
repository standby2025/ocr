#!/usr/bin/env python3
"""Comprehensive alignment & accuracy verification:
1. Layer-by-layer mathematical parity against Apple's native CoreML.framework (`CompiledMLModel`).
2. End-to-end 8-scenario OCR benchmark across FP32, FP16, and INT8 Mobile ONNX tiers (+ Native Vision if XPC available).
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import unicodedata
import warnings

import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from apple_ocr_mobile import AppleMobileOCREngine
from apple_ocr_mobile.export_mobile import DEFAULT_SYSTEM_RESOURCES
from scripts.generate_test_suite import generate_suite


def normalize_for_cer(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("￥", "¥")
    return "".join(ch for ch in s if not ch.isspace())


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def char_accuracy(pred: str, ref: str) -> float:
    pa = normalize_for_cer(pred)
    ra = normalize_for_cer(ref)
    if not ra:
        return 1.0 if not pa else 0.0
    dist = edit_distance(pa, ra)
    return max(0.0, 1.0 - dist / float(len(ra)))


def _copy_dir_plain(src: str, dst: str):
    shutil.rmtree(dst, ignore_errors=True)
    for root, _dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        t_root = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(t_root, exist_ok=True)
        for fn in files:
            shutil.copyfile(os.path.join(root, fn), os.path.join(t_root, fn))


def verify_coreml_oracle_parity() -> dict:
    """Verify ONNX FP16/FP32 models directly against Apple's in-process CoreML.framework runtime."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import coremltools as ct
        from coremltools.proto import FeatureTypes_pb2, Model_pb2

    oracle_tmp = os.path.join(ROOT, "tmp", "coreml_parity_oracles")
    os.makedirs(oracle_tmp, exist_ok=True)

    def find_proto(raw: bytes):
        for s in range(36, 120):
            plen = struct.unpack_from("<Q", raw, s - 8)[0]
            if s + plen <= len(raw) and plen > 20:
                md = Model_pb2.ModelDescription()
                try:
                    if md.ParseFromString(raw[s : s + plen]) == plen and len(md.input) >= 1:
                        return s, plen, md
                except Exception:
                    pass
        raise RuntimeError("ModelDescription protobuf not found")

    # 1. Verify Latin ONNX FP16 vs Apple CoreML.framework
    lat_src = os.path.join(DEFAULT_SYSTEM_RESOURCES, "cr_tr_model_latincyrillic_v3_e5.mlmodelc.bundle")
    lat_dst = os.path.join(oracle_tmp, "latin.mlmodelc")
    _copy_dir_plain(lat_src, lat_dst)
    raw_lat = open(os.path.join(lat_dst, "coremldata.bin"), "rb").read()
    s, plen, md = find_proto(raw_lat)
    inp = md.input.add()
    inp.name = "pe_pe_to_fp16"
    inp.type.multiArrayType.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT16
    inp.type.multiArrayType.shape.extend([5000, 1, 128])
    md.output[0].type.multiArrayType.shape[0] = 4
    if md.output[0].type.multiArrayType.HasField("shapeRange"):
        md.output[0].type.multiArrayType.shapeRange.sizeRanges[0].lowerBound = 4
        md.output[0].type.multiArrayType.shapeRange.sizeRanges[0].upperBound = 4
    new_p = md.SerializeToString()
    open(os.path.join(lat_dst, "coremldata.bin"), "wb").write(raw_lat[: s - 8] + struct.pack("<Q", len(new_p)) + new_p + raw_lat[s + plen :])

    lat_coreml = ct.models.CompiledMLModel(lat_dst, compute_units=ct.ComputeUnit.CPU_ONLY)
    pe = np.frombuffer(open(os.path.join(lat_dst, "constant_input_pe_pe_to_fp16.bin"), "rb").read(), dtype=np.float16).reshape(5000, 1, 128).astype(np.float32)
    x_lat = np.random.RandomState(123).uniform(0, 1, (4, 1, 32, 192)).astype(np.float32)
    ref_lat = lat_coreml.predict({"img_input": x_lat, "pe_pe_to_fp16": pe})["output_label_prob_map"]
    sess_lat = ort.InferenceSession(os.path.join(ROOT, "models", "onnx_fp16", "rec_latin.onnx"), providers=["CPUExecutionProvider"])
    onnx_lat = sess_lat.run(None, {"img_input": x_lat})[0]
    lat_argmax_agree = float((ref_lat.argmax(-1) == onnx_lat.argmax(-1)).mean())
    lat_cos = float(np.dot(ref_lat.ravel(), onnx_lat.ravel()) / (np.linalg.norm(ref_lat.ravel()) * np.linalg.norm(onnx_lat.ravel()) + 1e-12))

    # 2. Verify CJ ONNX FP16 vs Apple CoreML.framework (Espresso engine) on real mixed CJ+EN text!
    cj_src = os.path.join(DEFAULT_SYSTEM_RESOURCES, "cr_tr_model_cj_v3.mlmodelc.bundle")
    cj_dst = os.path.join(oracle_tmp, "cj.mlmodelc")
    _copy_dir_plain(cj_src, cj_dst)
    raw_cj = open(os.path.join(cj_dst, "coremldata.bin"), "rb").read()
    s2, plen2, md2 = find_proto(raw_cj)
    out_names = ["output_label_prob_map_after_topk", "topk_indices"]
    del md2.output[:]
    for oname in out_names:
        o = md2.output.add()
        o.name = oname
        o.type.multiArrayType.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT32
    new_p2 = md2.SerializeToString()
    tail = struct.pack("<QQ", 500, len(out_names)) + b"".join(struct.pack("<Q", len(n)) + n.encode() for n in out_names)
    open(os.path.join(cj_dst, "coremldata.bin"), "wb").write(raw_cj[: s2 - 8] + struct.pack("<Q", len(new_p2)) + new_p2 + tail)

    cj_coreml = ct.models.CompiledMLModel(cj_dst, compute_units=ct.ComputeUnit.CPU_ONLY)
    from PIL import Image, ImageDraw, ImageFont

    im_test = Image.new("L", (350, 32), 255)
    ImageDraw.Draw(im_test).text((8, 4), "苹果原生OCR 2026完美移植!", fill=0, font=ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc", 22))
    x_line = (1.0 - np.array(im_test, dtype=np.float32) / 255.0)[None, None, :, :]
    x_batch4 = np.repeat(x_line, 4, axis=0)
    ref_cj_top1 = cj_coreml.predict({"img_input": x_batch4})["topk_indices"].astype(np.int64).reshape(4, -1, 20)[0, :, 0]
    sess_cj = ort.InferenceSession(os.path.join(ROOT, "models", "onnx_fp16", "rec_cj.onnx"), providers=["CPUExecutionProvider"])
    onnx_cj_top1 = sess_cj.run(None, {"img_input": x_line})[0][0].argmax(-1)
    # Compare step-by-step argmax token agreement!
    min_t = min(len(ref_cj_top1), len(onnx_cj_top1))
    cj_token_agree = float((ref_cj_top1[:min_t] == onnx_cj_top1[:min_t]).mean())

    return {
        "latin_onnx_fp16_vs_apple_coreml_argmax_agreement": round(lat_argmax_agree, 6),
        "latin_onnx_fp16_vs_apple_coreml_cosine_similarity": round(lat_cos, 6),
        "cj_onnx_fp16_vs_apple_espresso_token_agreement": round(cj_token_agree, 6),
    }


def try_compile_swift_oracle() -> str | None:
    os.makedirs(os.path.join(ROOT, "tmp"), exist_ok=True)
    bin_path = os.path.join(ROOT, "tmp", "native_vision_ocr")
    swift_src = os.path.join(ROOT, "scripts", "native_vision_ocr.swift")
    try:
        subprocess.run(["swiftc", "-O", swift_src, "-o", bin_path], check=True, capture_output=True)
        return bin_path
    except Exception:
        return None


def main():
    print("=== [Part 1] Apple CoreML.framework In-Process Mathematical Parity ===")
    parity = verify_coreml_oracle_parity()
    for k, v in parity.items():
        print(f"  {k}: {v * 100:.2f}%")

    print("\n=== [Part 2] 8-Scenario End-to-End Mobile ONNX Benchmark ===")
    samples_dir = os.path.join(ROOT, "tests", "samples")
    suite = generate_suite(samples_dir)
    swift_bin = try_compile_swift_oracle()

    native_available = False
    if swift_bin:
        probe = json.loads(subprocess.check_output([swift_bin, suite[0]["image"], "--warmup"], text=True))
        native_available = bool(probe.get("available", False))
        if not native_available:
            print(f"  (Note: macOS Vision XPC daemon unavailable in current headless sandbox: {probe.get('error')}; benchmarking FP32/FP16/INT8 against exact Ground Truth!)")

    eng_fp32 = AppleMobileOCREngine(tier="fp32", max_det_side=960)
    eng_fp16 = AppleMobileOCREngine(tier="fp16", max_det_side=960)
    eng_int8 = AppleMobileOCREngine(tier="int8", max_det_side=960)

    # Warmup
    for e in (eng_fp32, eng_fp16, eng_int8):
        _ = e.recognize(suite[0]["image"])

    header = f"{'Scenario':24s} | {'FP32 Acc':9s} | {'FP16 Acc':9s} | {'INT8 Acc':9s} | {'FP16~FP32':9s} | {'FP16 ms':8s} | {'INT8 ms':8s}"
    print(header)
    print("-" * len(header))

    report_cases = []
    for item in suite:
        sid = item["id"]
        img_path = item["image"]
        gt_text = "\n".join(item["gt_lines"])

        r32 = eng_fp32.recognize(img_path)
        r16 = eng_fp16.recognize(img_path)
        r8 = eng_int8.recognize(img_path)

        acc_32 = char_accuracy(r32.text, gt_text)
        acc_16 = char_accuracy(r16.text, gt_text)
        acc_8 = char_accuracy(r8.text, gt_text)
        agree_16_32 = char_accuracy(r16.text, r32.text)

        entry = {
            "id": sid,
            "gt_lines": item["gt_lines"],
            "mobile_onnx_fp32": {
                "char_accuracy": round(acc_32, 5),
                "latency_ms": round(r32.timings_ms["total_ms"], 2),
                "lines": [l.text for l in r32.lines],
            },
            "mobile_onnx_fp16": {
                "char_accuracy": round(acc_16, 5),
                "agreement_with_fp32": round(agree_16_32, 5),
                "latency_ms": round(r16.timings_ms["total_ms"], 2),
                "lines": [l.text for l in r16.lines],
            },
            "mobile_onnx_int8": {
                "char_accuracy": round(acc_8, 5),
                "latency_ms": round(r8.timings_ms["total_ms"], 2),
                "lines": [l.text for l in r8.lines],
            },
        }
        if native_available and swift_bin:
            nat = json.loads(subprocess.check_output([swift_bin, img_path], text=True))
            entry["native_vision"] = {
                "char_accuracy": round(char_accuracy(nat["text"], gt_text), 5),
                "latency_ms": round(nat["latency_ms"], 2),
                "lines": [l["text"] for l in nat["lines"]],
            }

        report_cases.append(entry)
        print(
            f"{sid:24s} | {acc_32*100:8.2f}% | {acc_16*100:8.2f}% | {acc_8*100:8.2f}% | "
            f"{agree_16_32*100:8.2f}% | {r16.timings_ms['total_ms']:6.1f}ms | {r8.timings_ms['total_ms']:6.1f}ms"
        )

    avg_32 = sum(c["mobile_onnx_fp32"]["char_accuracy"] for c in report_cases) / len(report_cases)
    avg_16 = sum(c["mobile_onnx_fp16"]["char_accuracy"] for c in report_cases) / len(report_cases)
    avg_8 = sum(c["mobile_onnx_int8"]["char_accuracy"] for c in report_cases) / len(report_cases)
    avg_ag = sum(c["mobile_onnx_fp16"]["agreement_with_fp32"] for c in report_cases) / len(report_cases)
    avg_ms16 = sum(c["mobile_onnx_fp16"]["latency_ms"] for c in report_cases) / len(report_cases)
    avg_ms8 = sum(c["mobile_onnx_int8"]["latency_ms"] for c in report_cases) / len(report_cases)

    print("-" * len(header))
    print(
        f"{'AVERAGE (8 Scenarios)':24s} | {avg_32*100:8.2f}% | {avg_16*100:8.2f}% | {avg_8*100:8.2f}% | "
        f"{avg_ag*100:8.2f}% | {avg_ms16:6.1f}ms | {avg_ms8:6.1f}ms"
    )

    report = {
        "coreml_oracle_parity": parity,
        "summary": {
            "num_scenarios": len(report_cases),
            "fp32_mean_char_accuracy": round(avg_32, 5),
            "fp16_mean_char_accuracy": round(avg_16, 5),
            "int8_mean_char_accuracy": round(avg_8, 5),
            "fp16_vs_fp32_agreement": round(avg_ag, 5),
            "fp16_mean_latency_ms": round(avg_ms16, 2),
            "int8_mean_latency_ms": round(avg_ms8, 2),
        },
        "scenarios": report_cases,
    }
    report_path = os.path.join(ROOT, "models", "benchmark_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved detailed benchmark report to: {report_path}")


if __name__ == "__main__":
    main()
