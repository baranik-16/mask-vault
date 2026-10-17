"""Dependency providers for local structured PII detection."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from mask_vault.core.config import get_settings
from mask_vault.modules.document_intelligence.pii.contextual_address import (
    ContextualAddressDetector,
)
from mask_vault.modules.document_intelligence.pii.contextual_ner import (
    ContextualNerDetector,
)

if TYPE_CHECKING:
    from mask_vault.modules.document_intelligence.pii.custom_contextual_model import (
        CustomContextualPiiDetector,
    )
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


@lru_cache(maxsize=1)
def get_contextual_ner_detector() -> ContextualNerDetector:
    """Load the configured local contextual NER model once per process."""

    settings = get_settings()

    return ContextualNerDetector(
        model_name=settings.contextual_ner_model,
        evidence_score=settings.contextual_ner_evidence_score,
    )


@lru_cache(maxsize=1)
def get_custom_contextual_shadow_detector() -> CustomContextualPiiDetector:
    """Load the custom contextual model for diagnostic shadow inference."""

    from mask_vault.modules.document_intelligence.pii.custom_contextual_model import (
        CustomContextualPiiDetector,
    )

    settings = get_settings()

    return CustomContextualPiiDetector(
        checkpoint_path=settings.contextual_ner_shadow_checkpoint_path,
        vocabulary_path=settings.contextual_ner_shadow_vocabulary_path,
        evidence_score=settings.contextual_ner_shadow_evidence_score,
    )


@lru_cache(maxsize=1)
def get_contextual_address_detector() -> ContextualAddressDetector:
    """Return the configured local contextual address recognizer."""

    settings = get_settings()

    return ContextualAddressDetector(
        evidence_score=settings.contextual_address_evidence_score,
    )
