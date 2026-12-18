"""CRAFT-v3 text detection post-processing, rotated quad extraction, and perspective line cropping."""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np


SCRIPT_ID_TO_NAME = {
    0: "background",
    1: "unknown",
    2: "latin",
    3: "cj",
    4: "korean",
    5: "thai",
    6: "arabic",
    7: "devanagari",
    8: "symbols",
}


@dataclass
class DetectedLine:
    polygon: np.ndarray          # float32 [4, 2] ordered (tl, tr, br, bl) in original image coords
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) axis-aligned bounds
    det_score: float
    script: str                  # "cj" | "latin" | "korean" | "arabic" | "devanagari" | "thai"
    script_probs: dict[str, float]
    is_vertical: bool
    angle_deg: float
    crop_rgb: np.ndarray         # Rectified horizontal RGB crop [Hc, Wc, 3]


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points consistently as (top-left, top-right, bottom-right, bottom-left)."""
    pts = np.asarray(pts, dtype=np.float32)
    # Sort by x first to get left-most 2 and right-most 2
    idx_x = np.argsort(pts[:, 0])
    left = pts[idx_x[:2]]
    right = pts[idx_x[2:]]
    tl, bl = left[np.argsort(left[:, 1])]
    tr, br = right[np.argsort(right[:, 1])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _expand_quad(quad: np.ndarray, pad_x_ratio: float = 0.44, pad_y_ratio: float = 0.35) -> np.ndarray:
    """Expand an ordered quad (tl, tr, br, bl) along its local horizontal and vertical unit vectors."""
    tl, tr, br, bl = quad
    vec_x = (tr - tl) + (br - bl)
    len_x = float(np.linalg.norm(vec_x)) * 0.5
    ux = vec_x / max(1e-6, float(np.linalg.norm(vec_x)))

    vec_y = (bl - tl) + (br - tr)
    len_y = float(np.linalg.norm(vec_y)) * 0.5
    uy = vec_y / max(1e-6, float(np.linalg.norm(vec_y)))

    short_side = min(len_x, len_y)
    dx = ux * max(2.0, short_side * pad_x_ratio)
    dy = uy * max(2.0, short_side * pad_y_ratio)

    return np.array(
        [
            tl - dx - dy,
            tr + dx - dy,
            br + dx + dy,
            bl - dx + dy,
        ],
        dtype=np.float32,
    )


def warp_quad_crop(image_rgb: np.ndarray, quad: np.ndarray, is_vertical: bool = False) -> np.ndarray:
    """Perspective-warp a 4-point quad from `image_rgb` into an upright horizontal strip."""
    h_img, w_img = image_rgb.shape[:2]
    q = quad.copy()
    q[:, 0] = np.clip(q[:, 0], 0, w_img - 1)
    q[:, 1] = np.clip(q[:, 1], 0, h_img - 1)

    tl, tr, br, bl = q
    width = int(round(max(float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl)))))
    height = int(round(max(float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr)))))
    width = max(8, width)
    height = max(8, height)

    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    crop = cv2.warpPerspective(image_rgb, M, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    if is_vertical and height > width * 1.3:
        # Rotate 90 degrees counter-clockwise so vertical strip becomes horizontal [W, H]
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop


def compute_detector_canvas(
    image_rgb: np.ndarray,
    max_side: int = 1280,
    min_side: int = 384,
) -> tuple[np.ndarray, float, float]:
    """Resize RGB image to multiples of 32 preserving aspect ratio cleanly."""
    h, w = image_rgb.shape[:2]
    scale = 1.0
    longest = max(h, w)
    shortest = min(h, w)
    if longest > max_side:
        scale = max_side / float(longest)
    elif shortest < min_side and longest * (min_side / float(max(1, shortest))) <= max_side:
        scale = min(1.5, min_side / float(max(1, shortest)))

    new_w = max(64, int(round((w * scale) / 32.0)) * 32)
    new_h = max(64, int(round((h * scale) / 32.0)) * 32)
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    sx = w / float(new_w)
    sy = h / float(new_h)
    return resized, sx, sy


def extract_lines_from_maps(
    image_rgb: np.ndarray,
    region_score: np.ndarray,          # [H2, W2] (input / 2)
    link_h: np.ndarray,                # [H2, W2]
    link_v: np.ndarray,                # [H2, W2]
    script_feature: np.ndarray,        # [9, H4, W4] (input / 4)
    orientation_score: np.ndarray,     # [9, H4, W4]
    sx: float,
    sy: float,
    region_thresh: float = 0.72,
    peak_thresh: float = 1.10,
    link_thresh: float = 0.35,
    pad_x_ratio: float = 0.44,
    pad_y_ratio: float = 0.35,
) -> list[DetectedLine]:
    """Extract horizontal, rotated, and vertical text lines from CRAFT-v3 heatmaps."""
    h_img, w_img = image_rgb.shape[:2]
    h2, w2 = region_score.shape
    h4, w4 = script_feature.shape[1], script_feature.shape[2]

    # 1. Horizontal / tilted lines: connect character centers using horizontal affinity `link_h`
    horiz_mask = ((region_score >= region_thresh) | (link_h >= link_thresh)).astype(np.uint8)
    # 2. Vertical / 90-deg lines: regions strongly linked vertically where horizontal link is absent
    vert_mask = (((region_score >= region_thresh) & (link_h < 0.25) & (link_v >= 0.15)) | (link_v >= link_thresh)).astype(
        np.uint8
    )

    detected: list[DetectedLine] = []

    for is_vert, bin_mask in [(False, horiz_mask), (True, vert_mask)]:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
        for lbl in range(1, num_labels):
            x0, y0, bw, bh, area = stats[lbl]
            if area < 6 or (bw < 3 and bh < 3):
                continue

            sub_labels = labels[y0 : y0 + bh, x0 : x0 + bw] == lbl
            sub_reg = region_score[y0 : y0 + bh, x0 : x0 + bw]
            peak_val = float(sub_reg[sub_labels].max()) if sub_labels.any() else 0.0
            if peak_val < peak_thresh:
                continue

            # For vertical pass, skip tiny isolated dots that aren't elongated vertically
            if is_vert and bh < bw * 1.15 and float(link_v[y0 : y0 + bh, x0 : x0 + bw][sub_labels].max()) < 0.5:
                continue

            # Build contour on local mask to fit minimum-area rotated rectangle
            comp_u8 = (sub_labels.astype(np.uint8)) * 255
            contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rect)  # [4, 2] in local sub-window coords
            box[:, 0] = (box[:, 0] + x0) * 2.0 * sx
            box[:, 1] = (box[:, 1] + y0) * 2.0 * sy

            quad = _order_quad_points(box)
            quad = _expand_quad(quad, pad_x_ratio=pad_x_ratio, pad_y_ratio=pad_y_ratio)
            quad[:, 0] = np.clip(quad[:, 0], 0.0, float(w_img - 1))
            quad[:, 1] = np.clip(quad[:, 1], 0.0, float(h_img - 1))

            # Pool script_feature over foreground pixels at 1/4 scale
            sy0 = max(0, min(h4 - 1, y0 // 2))
            sy1 = max(sy0 + 1, min(h4, (y0 + bh + 1) // 2))
            sx0 = max(0, min(w4 - 1, x0 // 2))
            sx1 = max(sx0 + 1, min(w4, (x0 + bw + 1) // 2))
            sf_patch = script_feature[:, sy0:sy1, sx0:sx1]
            reg_patch = cv2.resize(sub_reg, (sx1 - sx0, sy1 - sy0), interpolation=cv2.INTER_AREA)
            fg_weights = np.clip(reg_patch, 0.0, None)
            w_sum = float(fg_weights.sum())
            if w_sum > 1e-4:
                sf_vec = (sf_patch * fg_weights[None, :, :]).sum(axis=(1, 2)) / w_sum
            else:
                sf_vec = sf_patch.mean(axis=(1, 2))

            raw_probs = {SCRIPT_ID_TO_NAME[i]: float(sf_vec[i]) for i in range(1, min(9, len(sf_vec)))}
            fg_total = max(1e-6, sum(raw_probs.values()))
            s_probs = {k: v / fg_total for k, v in raw_probs.items()}

            # Foreground-normalized script probabilities (contrast-invariant!):
            # Channels 3 ("cj") + 4 ("korean") jointly represent East Asian CJK/Hangul strokes.
            cjk_fg = s_probs.get("cj", 0.0) + s_probs.get("korean", 0.0)
            lat_fg = s_probs.get("latin", 0.0)

            if cjk_fg >= 0.04:
                chosen_script = "cj"
            elif s_probs.get("arabic", 0.0) >= 0.35 and s_probs.get("arabic", 0.0) > lat_fg:
                chosen_script = "arabic"
            elif s_probs.get("thai", 0.0) >= 0.75 and lat_fg < 0.20:
                chosen_script = "thai"
            else:
                chosen_script = "latin"

            dx_line = float(quad[1, 0] - quad[0, 0])
            dy_line = float(quad[1, 1] - quad[0, 1])
            angle_deg = math.degrees(math.atan2(dy_line, dx_line))

            crop_rgb = warp_quad_crop(image_rgb, quad, is_vertical=is_vert)
            bx1 = int(max(0, math.floor(float(quad[:, 0].min()))))
            by1 = int(max(0, math.floor(float(quad[:, 1].min()))))
            bx2 = int(min(w_img, math.ceil(float(quad[:, 0].max()))))
            by2 = int(min(h_img, math.ceil(float(quad[:, 1].max()))))

            # Normalize det_score into [0, 1] confidence
            det_conf = float(min(1.0, peak_val / 3.5))
            detected.append(
                DetectedLine(
                    polygon=quad,
                    bbox=(bx1, by1, bx2, by2),
                    det_score=det_conf,
                    script=chosen_script,
                    script_probs=s_probs,
                    is_vertical=is_vert,
                    angle_deg=angle_deg,
                    crop_rgb=crop_rgb,
                )
            )

    return _deduplicate_overlapping_boxes(detected)


def _deduplicate_overlapping_boxes(lines: list[DetectedLine], iou_thresh: float = 0.55) -> list[DetectedLine]:
    if len(lines) <= 1:
        return lines
    order = sorted(range(len(lines)), key=lambda i: lines[i].det_score * (lines[i].bbox[2] - lines[i].bbox[0]), reverse=True)
    kept: list[DetectedLine] = []
    for idx in order:
        cand = lines[idx]
        x1, y1, x2, y2 = cand.bbox
        area_c = max(1, (x2 - x1) * (y2 - y1))
        dup = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k.bbox
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                area_k = max(1, (kx2 - kx1) * (ky2 - ky1))
                overlap = inter / float(min(area_c, area_k))
                if overlap >= iou_thresh:
                    dup = True
                    break
        if not dup:
            kept.append(cand)
    return kept
