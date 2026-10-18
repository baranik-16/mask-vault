"""Contracts for independent sanitized-output verification."""

from __future__ import annotations

from dataclasses import dataclass

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)


@dataclass(frozen=True, slots=True)
class VerificationRegion:
    """One region expected to be irreversibly sanitized."""

    page_number: int
    bbox: NormalizedBoundingBox

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError(
                "page_number must be greater than or equal to 1"
            )


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Evidence returned only after all verification checks pass."""

    media_type: str
    page_count: int
    region_count: int
    sha256_hex: str
    byte_size: int
