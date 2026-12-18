"""Apple OCR Mobile: Extraction, conversion, and cross-platform mobile OCR engine."""

from .pipeline import AppleMobileOCREngine, OCRResult
from .layout_merger import OCRLine

__all__ = ["AppleMobileOCREngine", "OCRResult", "OCRLine"]
__version__ = "1.0.0"
