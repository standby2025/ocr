"""Line crop normalization, dynamic mini-batching, and CTC greedy/beam decoding."""

from __future__ import annotations

import json
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class Vocab:
    name: str
    num_classes: int
    blank_index: int
    chars: list[str]
    codepoints: list[int]

    @classmethod
    def from_json(cls, path: str) -> "Vocab":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            name=d["name"],
            num_classes=d["num_classes"],
            blank_index=d["blank_index"],
            chars=d["chars"],
            codepoints=d["codepoints"],
        )


def preprocess_line_crop(
    crop_rgb: np.ndarray,
    target_height: int = 32,
    width_multiple: int = 16,
    max_width: int = 3072,
) -> np.ndarray:
    """Normalize an RGB line crop into `[1, target_height, W_padded]` float32 in `[0, 1]`
    with background anchored near `0.0` (seamless with CNN zero-padding on both Light & Dark mode!).
    """
    h, w = crop_rgb.shape[:2]
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY) if crop_rgb.ndim == 3 else crop_rgb

    scale = target_height / float(max(1, h))
    new_w = max(16, min(max_width, int(round(w * scale))))
    interp = cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA
    resized = cv2.resize(gray, (new_w, target_height), interpolation=interp)

    arr = resized.astype(np.float32) / 255.0
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    bg = float(np.median(border))

    # Auto-polarity: ensure background is dark (~0) and text strokes are bright (~1)
    if bg > 0.5:
        arr = 1.0 - arr
        bg = 1.0 - bg

    arr = np.clip(arr - bg * 0.92, 0.0, 1.0)
    fg_peak = float(np.percentile(arr, 99.9))
    if fg_peak > 0.12:
        # Scale gently without clipping anti-aliased stroke edges!
        arr = np.clip(arr / max(0.32, fg_peak), 0.0, 1.0)

    total_w = new_w + 8
    rem = total_w % width_multiple
    if rem != 0:
        total_w += width_multiple - rem
    right_pad = total_w - new_w - 4
    padded = np.pad(arr, ((0, 0), (4, right_pad)), mode="constant", constant_values=0.0)
    return padded[None, :, :].astype(np.float32)


def ctc_greedy_decode(probs: np.ndarray, vocab: Vocab) -> tuple[str, float]:
    """Decode a single sequence probability matrix `[T, C]` with CTC blank collapse."""
    ids = np.argmax(probs, axis=-1)
    blank = vocab.blank_index
    chars = vocab.chars

    out_chars: list[str] = []
    confs: list[float] = []
    prev = -1
    for t, idx in enumerate(ids):
        c = int(idx)
        if c != blank and c != prev:
            ch = chars[c]
            if ch:
                out_chars.append(ch)
                confs.append(float(probs[t, c]))
        prev = c

    text = "".join(out_chars).strip()
    # Collapse accidental double spaces only if edge artifacts occur, keep real interior spacing
    mean_conf = float(np.mean(confs)) if confs else 0.0
    return text, mean_conf


def batch_recognize_tensors(
    session,
    tensors: list[np.ndarray],
    vocab: Vocab,
    max_batch_size: int = 8,
) -> list[tuple[str, float]]:
    """Bucket variable-width `[1, 32, W_i]` line tensors by width and run batched ONNX inference."""
    if not tensors:
        return []

    n = len(tensors)
    order = sorted(range(n), key=lambda i: tensors[i].shape[2])
    results: list[tuple[str, float]] = [("", 0.0)] * n

    start = 0
    while start < n:
        end = min(n, start + max_batch_size)
        # Keep widths within 1.5x inside a single batch to minimize zero-padding waste
        w_min = tensors[order[start]].shape[2]
        batch_indices = [order[start]]
        for k in range(start + 1, end):
            if tensors[order[k]].shape[2] <= max(w_min + 96, int(w_min * 1.6)):
                batch_indices.append(order[k])
            else:
                break
        start += len(batch_indices)

        w_max = max(tensors[i].shape[2] for i in batch_indices)
        batch_arr = np.zeros((len(batch_indices), 1, 32, w_max), dtype=np.float32)
        valid_steps: list[int] = []
        for bi, orig_idx in enumerate(batch_indices):
            t = tensors[orig_idx]
            wi = t.shape[2]
            batch_arr[bi, :, :, :wi] = t
            valid_steps.append(wi)

        probs_batch = session.run(None, {"img_input": batch_arr})[0]  # [B, T_max, C]
        t_max = probs_batch.shape[1]
        stride = max(1, round(w_max / float(t_max)))

        for bi, orig_idx in enumerate(batch_indices):
            t_valid = min(t_max, max(1, math.ceil(valid_steps[bi] / float(stride))))
            results[orig_idx] = ctc_greedy_decode(probs_batch[bi, :t_valid], vocab)

    return results


import math  # noqa: E402
