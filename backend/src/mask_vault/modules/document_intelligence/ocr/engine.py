"""OCR engine contracts independent of a concrete runtime."""

from __future__ import annotations

from typing import Protocol

from mask_vault.modules.document_intelligence.extraction.types import ExtractedTextSpan


class OcrEngine(Protocol):
    """Recognize text regions from one rasterized page."""

    def recognize(self, image_bytes: bytes) -> list[ExtractedTextSpan]:
        """Return normalized OCR spans for one image."""
        ...
