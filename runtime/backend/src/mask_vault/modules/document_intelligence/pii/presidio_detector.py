"""Local Microsoft Presidio adapter for structured/global PII recognizers."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from mask_vault.core.exceptions import AppError
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)

_PRESIDIO_ENTITY_MAP = {
    "EMAIL_ADDRESS": EntityType.EMAIL_ADDRESS,
    "PHONE_NUMBER": EntityType.PHONE_NUMBER,
    "IBAN_CODE": EntityType.IBAN,
    "DATE_TIME": EntityType.DATE_TIME,
}


class PresidioStructuredDetector:
    """Run selected Presidio recognizers without exposing text to external services."""

    def __init__(
        self,
        *,
        language: str,
        spacy_model: str,
        min_confidence: float,
    ) -> None:
        try:
            analyzer_module = import_module("presidio_analyzer")
            nlp_module = import_module("presidio_analyzer.nlp_engine")
            analyzer_class = analyzer_module.AnalyzerEngine
            provider_class = nlp_module.NlpEngineProvider
        except (ImportError, AttributeError) as exc:
            raise AppError(
                code="pii_runtime_unavailable",
                message=(
                    "Local PII detection runtime is not installed. Run "
                    "scripts/install-pii.ps1 from the project root."
                ),
                status_code=503,
            ) from exc

        try:
            provider = provider_class(
                nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": language, "model_name": spacy_model}],
                }
            )
            nlp_engine = provider.create_engine()
            self._analyzer: Any = analyzer_class(
                nlp_engine=nlp_engine,
                supported_languages=[language],
            )
        except Exception as exc:
            raise AppError(
                code="pii_initialization_failed",
                message=(
                    "The local PII analyzer could not be initialized. Run "
                    "scripts/install-pii.ps1 to prepare the configured NLP model."
                ),
                status_code=503,
            ) from exc

        self._language = language
        self._min_confidence = min_confidence

    def detect(self, page: PageTextIndex) -> list[DetectionCandidate]:
        if not page.text:
            return []
        try:
            results = self._analyzer.analyze(
                text=page.text,
                language=self._language,
                entities=list(_PRESIDIO_ENTITY_MAP),
                score_threshold=self._min_confidence,
            )
        except Exception as exc:
            raise AppError(
                code="pii_inference_failed",
                message="Local PII analysis could not process a document page.",
                status_code=500,
            ) from exc

        output: list[DetectionCandidate] = []
        for result in results:
            entity_type = _PRESIDIO_ENTITY_MAP.get(str(result.entity_type))
            if entity_type is None:
                continue
            start = int(result.start)
            end = int(result.end)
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
                    confidence=min(max(float(result.score), 0.0), 1.0),
                    sources=[DetectorSource.PRESIDIO],
                )
            )
        return output
