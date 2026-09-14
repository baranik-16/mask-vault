"""Local contextual named-entity recognition for document intelligence."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from mask_vault.core.exceptions import AppError
from mask_vault.modules.document_intelligence.pii.ner_reconciliation import (
    reconcile_contextual_ner_candidates,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)

_SPACY_ENTITY_MAP = {
    "PERSON": EntityType.PERSON_NAME,
    "ORG": EntityType.ORGANIZATION,
    "GPE": EntityType.LOCATION,
    "LOC": EntityType.LOCATION,
    "FAC": EntityType.LOCATION,
}


class ContextualNerDetector:
    """Detect contextual entities using a local spaCy NER model."""

    def __init__(
        self,
        *,
        model_name: str,
        evidence_score: float,
    ) -> None:
        try:
            spacy_module = import_module("spacy")
        except ImportError as exc:
            raise AppError(
                code="contextual_ner_runtime_unavailable",
                message=(
                    "The local contextual NER runtime is not installed. "
                    "Run scripts/install-pii.ps1 from the project root."
                ),
                status_code=503,
            ) from exc

        try:
            self._nlp: Any = spacy_module.load(
                model_name,
                disable=[
                    "tagger",
                    "parser",
                    "attribute_ruler",
                    "lemmatizer",
                ],
            )
        except Exception as exc:
            raise AppError(
                code="contextual_ner_initialization_failed",
                message=(
                    "The configured local contextual NER model could not be loaded. "
                    "Run scripts/install-pii.ps1 to prepare the NLP model."
                ),
                status_code=503,
            ) from exc

        self._evidence_score = evidence_score

    def detect(self, page: PageTextIndex) -> list[DetectionCandidate]:
        """Return coordinate-aware contextual entities for one reconstructed page."""

        if not page.text:
            return []

        try:
            document = self._nlp(page.text)
        except Exception as exc:
            raise AppError(
                code="contextual_ner_inference_failed",
                message="Local contextual NER could not process a document page.",
                status_code=500,
            ) from exc

        output: list[DetectionCandidate] = []

        for entity in document.ents:
            entity_type = _SPACY_ENTITY_MAP.get(str(entity.label_))
            if entity_type is None:
                continue

            start = int(entity.start_char)
            end = int(entity.end_char)

            if start < 0 or end <= start or end > len(page.text):
                continue

            bbox = page.bbox_for_range(start, end)
            if bbox is None:
                continue

            output.append(
                DetectionCandidate(
                    entity_type=entity_type,
                    page_number=page.page_number,
                    text=page.text[start:end],
                    start=start,
                    end=end,
                    bbox=bbox,
                    confidence=self._evidence_score,
                    sources=[DetectorSource.CONTEXTUAL_NER],
                )
            )

        return reconcile_contextual_ner_candidates(
            page,
            output,
        )
