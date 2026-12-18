"""End-to-end automated test suite for Apple Mobile OCR extraction, ONNX models, Python SDK, CLI, and C++17 engine."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import unittest

import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from apple_ocr_mobile import AppleMobileOCREngine


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace("￥", "¥")
    return "".join(ch for ch in s if not ch.isspace())


def _edit_dist(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]


def _acc(pred: str, ref: str) -> float:
    pa, ra = _norm(pred), _norm(ref)
    return max(0.0, 1.0 - _edit_dist(pa, ra) / max(1, len(ra)))


class TestAppleMobileOCR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models_dir = os.path.join(ROOT, "models")
        cls.samples_dir = os.path.join(ROOT, "tests", "samples")
        with open(os.path.join(cls.models_dir, "manifest.json"), "r", encoding="utf-8") as f:
            cls.manifest = json.load(f)
        with open(os.path.join(cls.samples_dir, "suite_manifest.json"), "r", encoding="utf-8") as f:
            cls.suite = {item["id"]: item for item in json.load(f)}
        cls.eng_fp16 = AppleMobileOCREngine(tier="fp16", max_det_side=960)
        cls.eng_int8 = AppleMobileOCREngine(tier="int8", max_det_side=960)

    def test_01_manifest_and_checksums(self):
        expected_models = {
            "detector",
            "rec_cj",
            "rec_latin",
            "orientation",
            "rec_korean",
            "rec_arabic",
            "rec_devanagari",
            "rec_thai",
        }
        self.assertEqual(set(self.manifest["models"].keys()), expected_models)
        for mkey, minfo in self.manifest["models"].items():
            for tier in ("onnx_fp32", "onnx_fp16", "onnx_int8"):
                tinfo = minfo["tiers"][tier]
                fpath = os.path.join(self.models_dir, tinfo["path"])
                self.assertTrue(os.path.exists(fpath), f"Missing {fpath}")
                self.assertEqual(os.path.getsize(fpath), tinfo["size_bytes"])
                with open(fpath, "rb") as bf:
                    h = hashlib.sha256(bf.read()).hexdigest()
                self.assertEqual(h, tinfo["sha256"], f"Checksum mismatch for {mkey}/{tier}")

    def test_02_dynamic_shapes_onnx(self):
        det = ort.InferenceSession(
            os.path.join(self.models_dir, "onnx_fp16", "detector.onnx"),
            providers=["CPUExecutionProvider"],
        )
        outs = det.run(None, {"img_input": np.zeros((1, 3, 384, 640), dtype=np.float32)})
        self.assertEqual(outs[3].shape, (1, 1, 192, 320))  # region_score

        cj = ort.InferenceSession(
            os.path.join(self.models_dir, "onnx_fp16", "rec_cj.onnx"),
            providers=["CPUExecutionProvider"],
        )
        probs = cj.run(None, {"img_input": np.zeros((3, 1, 32, 240), dtype=np.float32)})[0]
        self.assertEqual(probs.shape, (3, 60, 21677))

    def test_03_end_to_end_accuracy_all_scenarios(self):
        for sid, item in self.suite.items():
            gt = "\n".join(item["gt_lines"])
            r16 = self.eng_fp16.recognize(item["image"])
            r8 = self.eng_int8.recognize(item["image"])
            a16 = _acc(r16.text, gt)
            a8 = _acc(r8.text, gt)
            self.assertGreaterEqual(a16, 0.97, f"FP16 accuracy too low on {sid}: {a16:.4f}")
            self.assertGreaterEqual(a8, 0.97, f"INT8 accuracy too low on {sid}: {a8:.4f}")

    def test_04_slim_two_model_mode(self):
        # Verify 10.1MB Slim Mode (`detector.onnx` + `rec_cj.onnx` only, without `rec_latin.onnx`)
        with tempfile.TemporaryDirectory() as tmpdir:
            os.makedirs(os.path.join(tmpdir, "onnx_int8"))
            os.makedirs(os.path.join(tmpdir, "vocabs"))
            shutil.copyfile(
                os.path.join(self.models_dir, "onnx_int8", "detector.onnx"),
                os.path.join(tmpdir, "onnx_int8", "detector.onnx"),
            )
            shutil.copyfile(
                os.path.join(self.models_dir, "onnx_int8", "rec_cj.onnx"),
                os.path.join(tmpdir, "onnx_int8", "rec_cj.onnx"),
            )
            shutil.copyfile(
                os.path.join(self.models_dir, "vocabs", "vocab_cj.json"),
                os.path.join(tmpdir, "vocabs", "vocab_cj.json"),
            )
            slim_engine = AppleMobileOCREngine(models_root=tmpdir, tier="int8", enable_extra_langs=False)
            res = slim_engine.recognize(self.suite["01_macos_ui_mixed"]["image"])
            acc = _acc(res.text, "\n".join(self.suite["01_macos_ui_mixed"]["gt_lines"]))
            self.assertGreaterEqual(acc, 0.95)

    def test_05_cli_json_and_cpp_native_engine(self):
        py_bin = sys.executable
        cli_out = subprocess.check_output(
            [py_bin, os.path.join(ROOT, "cli.py"), self.suite["03_receipt_invoice"]["image"], "--tier", "int8", "--json"],
            text=True,
        )
        parsed = json.loads(cli_out)
        self.assertEqual(len(parsed["lines"]), 5)
        self.assertIn("2,499.00", parsed["text"])

        # Compile and run C++17 native engine in an isolated temp directory
        with tempfile.TemporaryDirectory() as build_dir:
            subprocess.run(["cmake", "-S", os.path.join(ROOT, "mobile", "cpp"), "-B", build_dir], check=True)
            subprocess.run(["cmake", "--build", build_dir], check=True)
            ort_dylib = os.path.join(
                os.path.dirname(os.path.dirname(py_bin)),
                "lib",
                f"python{sys.version_info.major}.{sys.version_info.minor}",
                "site-packages",
                "onnxruntime",
                "capi",
                "libonnxruntime.1.32.0.dylib",
            )
            cpp_out = subprocess.check_output(
                [
                    os.path.join(build_dir, "apple_ocr_cpp"),
                    self.suite["03_receipt_invoice"]["image"],
                    os.path.join(self.models_dir, "onnx_int8"),
                    os.path.join(self.models_dir, "vocabs"),
                    ort_dylib,
                ],
                text=True,
            )
            acc_cpp = _acc(cpp_out, "\n".join(self.suite["03_receipt_invoice"]["gt_lines"]))
            self.assertGreaterEqual(acc_cpp, 0.98)


if __name__ == "__main__":
    unittest.main(verbosity=2)
