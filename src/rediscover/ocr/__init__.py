"""Phase 4 Hybrid Manuscript OCR/HTR pipeline (local first -> Gemini Vision escalation)."""

from rediscover.ocr.router import HybridOcrRouter, crop_image_bbox, evaluate_page_damage
from rediscover.ocr.schema import OcrDocument, OcrLine, OcrPage, OcrWord

__all__ = [
    "HybridOcrRouter",
    "OcrDocument",
    "OcrLine",
    "OcrPage",
    "OcrWord",
    "crop_image_bbox",
    "evaluate_page_damage",
]
