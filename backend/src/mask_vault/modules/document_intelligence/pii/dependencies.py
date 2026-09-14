"""Dependency providers for local structured PII detection."""

from functools import lru_cache

from mask_vault.core.config import get_settings
from mask_vault.modules.document_intelligence.pii.presidio_detector import (
    PresidioStructuredDetector,
)
from mask_vault.modules.document_intelligence.pii.structured import StructuredPatternDetector


@lru_cache(maxsize=1)
def get_structured_pattern_detector() -> StructuredPatternDetector:
    """Return the deterministic recognizer set."""

    return StructuredPatternDetector()


@lru_cache(maxsize=1)
def get_presidio_detector() -> PresidioStructuredDetector:
    """Load the local Presidio/spaCy analyzer once per application process."""

    settings = get_settings()
    return PresidioStructuredDetector(
        language=settings.pii_language,
        spacy_model=settings.pii_spacy_model,
        min_confidence=settings.pii_min_confidence,
    )
