"""Normalized coordinate-aware text extraction contracts."""

from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class PageContentKind(StrEnum):
    """High-level page representation selected by source inspection."""

    NATIVE_TEXT = "native_text"
    IMAGE_ONLY = "image_only"
    MIXED_CONTENT = "mixed_content"


class TextSource(StrEnum):
    """Origin of a normalized text span."""

    NATIVE_PDF = "native_pdf"
    OCR = "ocr"


class TextGranularity(StrEnum):
    """Spatial granularity of a normalized text span."""

    WORD = "word"
    LINE = "line"


class NormalizedBoundingBox(BaseModel):
    """Page-relative bounding box using a stable 0..1 coordinate space."""

    x0: float = Field(ge=0.0, le=1.0)
    y0: float = Field(ge=0.0, le=1.0)
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)


class ExtractedTextSpan(BaseModel):
    """Normalized native or OCR text region linked to its page coordinates."""

    text: str
    bbox: NormalizedBoundingBox
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: TextSource
    granularity: TextGranularity


class PageExtraction(BaseModel):
    """Normalized representation of one source page."""

    page_number: int = Field(ge=1)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    source_coordinate_unit: str
    content_kind: PageContentKind
    image_coverage_ratio: float = Field(ge=0.0, le=1.0)
    text_spans: list[ExtractedTextSpan] = Field(default_factory=list)
    # True only when extraction explicitly provides a trustworthy reading order.
    # Legacy manifests and caller-created pages default to spatial sorting.
    text_spans_in_reading_order: bool = False
    render_required: bool

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_word_manifests(cls, value: Any) -> Any:
        """Read schema-1 manifests produced before OCR unification.

        Existing encrypted artifacts can still be consumed while new artifacts use
        the semantically broader ``text_spans`` name.
        """

        if isinstance(value, dict) and "text_spans" not in value and "words" in value:
            migrated = dict(value)
            words = []
            for item in migrated.pop("words", []):
                word = dict(item)
                word.setdefault("source", TextSource.NATIVE_PDF.value)
                word.setdefault("granularity", TextGranularity.WORD.value)
                words.append(word)
            migrated["text_spans"] = words
            return migrated
        return value


class ExtractionManifest(BaseModel):
    """Encrypted unified text/coordinate representation for downstream analysis."""

    schema_version: str = "2.0"
    document_id: UUID
    media_type: str
    pages: list[PageExtraction]
