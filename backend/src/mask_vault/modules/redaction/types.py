"""Contracts for permanent document sanitization."""

from __future__ import annotations

from dataclasses import dataclass

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)


@dataclass(frozen=True, slots=True)
class RedactionRegion:
    """One normalized page region that must be permanently removed."""

    page_number: int
    bbox: NormalizedBoundingBox

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("page_number must be greater than or equal to 1")


@dataclass(frozen=True, slots=True)
class SanitizedDocument:
    """Sanitized document bytes returned by the redaction engine."""

    content: bytes
    media_type: str
    redaction_count: int
