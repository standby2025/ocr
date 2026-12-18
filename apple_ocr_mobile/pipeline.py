"""End-to-end cross-platform Apple Mobile OCR Pipeline powered by ONNX Runtime."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from .detector_postprocess import DetectedLine, compute_detector_canvas, extract_lines_from_maps
from .layout_merger import OCRLine, sort_reading_order
from .recognizer_decode import Vocab, batch_recognize_tensors, preprocess_line_crop


@dataclass
class OCRResult:
    lines: list[OCRLine]
    text: str
    image_size: tuple[int, int]  # (width, height)
    timings_ms: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "image_size": {"width": self.image_size[0], "height": self.image_size[1]},
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "lines": [
                {
                    "text": l.text,
                    "confidence": round(l.confidence, 4),
                    "det_score": round(l.det_score, 4),
                    "script": l.script,
                    "bbox": list(l.bbox),
                    "polygon": [[round( float(px), 1), round(float(py), 1)] for px, py in l.polygon],
                    "is_vertical": l.is_vertical,
                }
                for l in self.lines
            ],
        }


class AppleMobileOCREngine:
    """Portable OCR Engine running Apple's extracted OCR models via ONNX Runtime.

    Works identically on macOS, Linux, Windows, Android (ONNX Runtime Mobile), and iOS.
    """

    def __init__(
        self,
        models_root: str | None = None,
        tier: str = "fp16",
        providers: list[str] | None = None,
        max_det_side: int = 1280,
        enable_extra_langs: bool = True,
        check_upside_down: bool = True,
    ):
        if models_root is None:
            models_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        self.models_root = models_root
        tier_dir = tier if tier.startswith("onnx_") else f"onnx_{tier}"
        self.onnx_dir = os.path.join(models_root, tier_dir)
        self.vocabs_dir = os.path.join(models_root, "vocabs")
        self.max_det_side = max_det_side
        self.check_upside_down = check_upside_down

        if providers is None:
            providers = ["CPUExecutionProvider"]
        self.providers = providers

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 4)

        self.det_session = ort.InferenceSession(
            os.path.join(self.onnx_dir, "detector.onnx"),
            sess_options=sess_opts,
            providers=self.providers,
        )
        self.det_out_names = [o.name for o in self.det_session.get_outputs()]

        self.recognizers: dict[str, tuple[ort.InferenceSession, Vocab]] = {}
        lang_map = [
            ("cj", "rec_cj.onnx", "vocab_cj.json", True),
            ("latin", "rec_latin.onnx", "vocab_latin.json", True),
            ("korean", "rec_korean.onnx", "vocab_korean.json", False),
            ("arabic", "rec_arabic.onnx", "vocab_arabic.json", False),
            ("devanagari", "rec_devanagari.onnx", "vocab_devanagari.json", False),
            ("thai", "rec_thai.onnx", "vocab_thai.json", False),
        ]
        for script_key, onnx_fn, vocab_fn, is_core in lang_map:
            if not is_core and not enable_extra_langs:
                continue
            mpath = os.path.join(self.onnx_dir, onnx_fn)
            vpath = os.path.join(self.vocabs_dir, vocab_fn)
            if os.path.exists(mpath) and os.path.exists(vpath):
                sess = ort.InferenceSession(mpath, sess_options=sess_opts, providers=self.providers)
                voc = Vocab.from_json(vpath)
                self.recognizers[script_key] = (sess, voc)

    def _detect_single_image(self, img_rgb: np.ndarray) -> list[DetectedLine]:
        canvas, sx, sy = compute_detector_canvas(img_rgb, max_side=self.max_det_side)
        inp = canvas.astype(np.float32).transpose(2, 0, 1)[None]
        raw_outs = self.det_session.run(None, {"img_input": inp})
        out_map = dict(zip(self.det_out_names, raw_outs))
        return extract_lines_from_maps(
            image_rgb=img_rgb,
            region_score=out_map["region_score"][0, 0],
            link_h=out_map["link_score_horizontal"][0, 0],
            link_v=out_map["link_score_vertical"][0, 0],
            script_feature=out_map["script_feature"][0],
            orientation_score=out_map["orientation_score"][0],
            sx=sx,
            sy=sy,
        )

    def _detect(self, img_rgb: np.ndarray) -> list[DetectedLine]:
        h, w = img_rgb.shape[:2]
        # Handle extreme long scroll screenshots (e.g. mobile 1080x5000) via overlapping horizontal bands
        if h > w * 2.6 and h > self.max_det_side * 1.4:
            slice_h = int(round(w * 1.8))
            overlap = max(96, int(round(w * 0.2)))
            all_lines: list[DetectedLine] = []
            y = 0
            while y < h:
                y_end = min(h, y + slice_h)
                if h - y_end < overlap and y_end < h:
                    y_end = h
                sub = img_rgb[y:y_end]
                sub_lines = self._detect_single_image(sub)
                for dl in sub_lines:
                    dl.polygon[:, 1] += y
                    bx1, by1, bx2, by2 = dl.bbox
                    dl.bbox = (bx1, by1 + y, bx2, by2 + y)
                    all_lines.append(dl)
                if y_end == h:
                    break
                y = y_end - overlap
            from .detector_postprocess import _deduplicate_overlapping_boxes

            return _deduplicate_overlapping_boxes(all_lines, iou_thresh=0.5)
        return self._detect_single_image(img_rgb)

    def recognize(self, image: str | Image.Image | np.ndarray) -> OCRResult:
        t0 = time.perf_counter()
        if isinstance(image, str):
            pil_img = Image.open(image).convert("RGB")
            img_rgb = np.array(pil_img, dtype=np.uint8)
        elif isinstance(image, Image.Image):
            img_rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        else:
            img_rgb = image
            if img_rgb.ndim == 2:
                img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
            elif img_rgb.shape[2] == 4:
                img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2RGB)

        h_img, w_img = img_rgb.shape[:2]
        t_prep = time.perf_counter()

        det_lines = self._detect(img_rgb)
        t_det = time.perf_counter()

        # Group detected lines by target recognizer script
        by_script: dict[str, list[tuple[int, np.ndarray]]] = {}
        for idx, dl in enumerate(det_lines):
            sk = dl.script if dl.script in self.recognizers else ("cj" if "cj" in self.recognizers else "latin")
            tensor = preprocess_line_crop(dl.crop_rgb)
            by_script.setdefault(sk, []).append((idx, tensor))

        decoded_map: dict[int, tuple[str, float, str]] = {}
        for sk, items in by_script.items():
            sess, voc = self.recognizers[sk]
            tensors = [t for _, t in items]
            outs = batch_recognize_tensors(sess, tensors, voc)
            for (orig_idx, _), (txt, conf) in zip(items, outs):
                decoded_map[orig_idx] = (txt, conf, sk)

        # Secondary script disambiguation (e.g. Korean vs CJ, or rare script vs Latin/CJ)
        for orig_idx, dl in enumerate(det_lines):
            txt, conf, sk = decoded_map[orig_idx]
            if conf < 0.85:
                candidates: list[str] = []
                if sk == "cj" and "korean" in self.recognizers:
                    candidates.append("korean")
                if sk != "cj" and "cj" in self.recognizers and (dl.script_probs.get("cj", 0.0) + dl.script_probs.get("korean", 0.0)) >= 0.02:
                    candidates.append("cj")
                if sk not in ("latin", "cj") and "latin" in self.recognizers:
                    candidates.append("latin")
                for alt_sk in candidates:
                    sess_alt, voc_alt = self.recognizers[alt_sk]
                    t_crop = preprocess_line_crop(dl.crop_rgb)
                    txt_alt, conf_alt = batch_recognize_tensors(sess_alt, [t_crop], voc_alt)[0]
                    if txt_alt and conf_alt > conf + 0.08:
                        decoded_map[orig_idx] = (txt_alt, conf_alt, alt_sk)
                        txt, conf, sk = txt_alt, conf_alt, alt_sk

        # Optional 180-degree flip check for rotated/vertical or low-confidence lines
        if self.check_upside_down:
            for orig_idx, dl in enumerate(det_lines):
                txt, conf, sk = decoded_map[orig_idx]
                if dl.is_vertical or conf < 0.72:
                    sess, voc = self.recognizers[sk]
                    flipped_crop = cv2.rotate(dl.crop_rgb, cv2.ROTATE_180)
                    t_flip = preprocess_line_crop(flipped_crop)
                    txt_f, conf_f = batch_recognize_tensors(sess, [t_flip], voc)[0]
                    if txt_f and conf_f > conf + 0.06:
                        decoded_map[orig_idx] = (txt_f, conf_f, sk)

        ocr_lines: list[OCRLine] = []
        for idx, dl in enumerate(det_lines):
            txt, conf, sk = decoded_map[idx]
            if not txt or conf < 0.20:
                continue
            # Also handle mixed CJ+English lines mistakenly routed to Latin when small CJK chars appear
            ocr_lines.append(
                OCRLine(
                    text=txt,
                    confidence=conf,
                    det_score=dl.det_score,
                    bbox=dl.bbox,
                    polygon=dl.polygon.tolist(),
                    script=sk,
                    is_vertical=dl.is_vertical,
                )
            )

        ordered_lines = sort_reading_order(ocr_lines)
        t_rec = time.perf_counter()

        full_text = "\n".join(l.text for l in ordered_lines)
        return OCRResult(
            lines=ordered_lines,
            text=full_text,
            image_size=(w_img, h_img),
            timings_ms={
                "load_ms": (t_prep - t0) * 1000.0,
                "detect_ms": (t_det - t_prep) * 1000.0,
                "recognize_ms": (t_rec - t_det) * 1000.0,
                "total_ms": (t_rec - t0) * 1000.0,
            },
        )
