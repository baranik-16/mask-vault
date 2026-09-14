"""Dependency providers for coordinate-aware document extraction."""

from functools import lru_cache

from mask_vault.core.config import get_settings
from mask_vault.modules.document_intelligence.extraction.image_processor import ImagePageNormalizer
from mask_vault.modules.document_intelligence.extraction.pdf_extractor import PdfCoordinateExtractor


@lru_cache(maxsize=1)
def get_pdf_coordinate_extractor() -> PdfCoordinateExtractor:
    settings = get_settings()
    return PdfCoordinateExtractor(
        render_dpi=settings.page_render_dpi,
        mixed_content_image_ratio=settings.mixed_content_image_ratio,
    )


@lru_cache(maxsize=1)
def get_image_page_normalizer() -> ImagePageNormalizer:
    return ImagePageNormalizer(max_deskew_degrees=get_settings().max_deskew_degrees)
