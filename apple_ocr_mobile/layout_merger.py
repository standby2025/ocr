"""Reading-order sorting and paragraph grouping for detected OCR lines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class OCRLine:
    text: str
    confidence: float
    det_score: float
    bbox: tuple[int, int, int, int]       # (x1, y1, x2, y2)
    polygon: list[list[float]]            # [[x, y], [x, y], [x, y], [x, y]]
    script: str
    is_vertical: bool = False


def sort_reading_order(lines: Sequence[OCRLine]) -> list[OCRLine]:
    """Sort OCR lines in natural top-to-bottom, left-to-right reading order.
    Lines whose vertical centers fall on the same horizontal band (`|cy_a - cy_b| < 0.45 * min_h`)
    are ordered left-to-right.
    """
    if not lines:
        return []

    # Initial sort by top-y
    items = list(lines)
    items.sort(key=lambda l: (0.5 * (l.bbox[1] + l.bbox[3]), l.bbox[0]))

    bands: list[list[OCRLine]] = []
    for ln in items:
        cy = 0.5 * (ln.bbox[1] + ln.bbox[3])
        h = max(1.0, float(ln.bbox[3] - ln.bbox[1]))
        placed = False
        for band in reversed(bands[-3:]):
            band_cy = sum(0.5 * (b.bbox[1] + b.bbox[3]) for b in band) / len(band)
            band_h = sum(max(1.0, float(b.bbox[3] - b.bbox[1])) for b in band) / len(band)
            if abs(cy - band_cy) <= 0.48 * min(h, band_h):
                band.append(ln)
                placed = True
                break
        if not placed:
            bands.append([ln])

    ordered: list[OCRLine] = []
    for band in bands:
        band.sort(key=lambda l: l.bbox[0])
        ordered.extend(band)
    return ordered
