"""Dependency providers for the local OCR runtime."""

from functools import lru_cache

from mask_vault.core.config import get_settings
from mask_vault.modules.document_intelligence.ocr.engine import OcrEngine
from mask_vault.modules.document_intelligence.ocr.paddle_engine import PaddleOcrEngine


@lru_cache(maxsize=1)
def get_ocr_engine() -> OcrEngine:
    """Load the configured OCR models once per application process."""

    settings = get_settings()
    return PaddleOcrEngine(
        language=settings.ocr_language,
        ocr_version=settings.ocr_version,
        device=settings.ocr_device,
        min_confidence=settings.ocr_min_confidence,
    )
