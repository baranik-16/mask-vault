"""Tests for document-aware identity-card semantic reconciliation."""

from __future__ import annotations

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.pii.identity_semantics import (
    reconcile_identity_document_candidates,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)

_TEXT = (
    "Name\n"
    "Priya Raman\n"
    "Father's Name\n"
    "Ravi Raman\n"
    "Date of Birth\n"
    "01/02/2000\n"
    "Income Tax Department\n"
    "Chennai\n"
)


def _page() -> PageExtraction:
    return PageExtraction(
        page_number=1,
        width=1000,
        height=700,
        source_coordinate_unit="pixels",
        content_kind=PageContentKind.IMAGE_ONLY,
        image_coverage_ratio=1.0,
        text_spans=[
            ExtractedTextSpan(
                text=_TEXT,
                bbox=NormalizedBoundingBox(
                    x0=0.05,
                    y0=0.05,
                    x1=0.95,
                    y1=0.90,
                ),
                confidence=0.99,
                source=TextSource.OCR,
                granularity=TextGranularity.LINE,
            )
        ],
        render_required=True,
    )


def _candidate(
    *,
    entity_type: EntityType,
    value: str,
    confidence: float = 0.75,
    source: DetectorSource = DetectorSource.CONTEXTUAL_NER,
) -> DetectionCandidate:
    start = _TEXT.index(value)

    return DetectionCandidate(
        entity_type=entity_type,
        page_number=1,
        text=value,
        start=start,
        end=start + len(value),
        bbox=NormalizedBoundingBox(
            x0=0.20,
            y0=0.20,
            x1=0.50,
            y1=0.25,
        ),
        confidence=confidence,
        sources=[source],
    )


def test_pan_semantics_labels_primary_and_secondary_names() -> None:
    result = reconcile_identity_document_candidates(
        document_type="pan_card",
        pages=[_page()],
        candidates=[
            _candidate(
                entity_type=EntityType.PERSON_NAME,
                value="Priya Raman",
            ),
            _candidate(
                entity_type=EntityType.PERSON_NAME,
                value="Ravi Raman",
            ),
        ],
    )

    assert [item.entity_type for item in result] == [
        EntityType.PERSON_NAME,
        EntityType.SECONDARY_PERSON_NAME,
    ]

    assert all(DetectorSource.DOCUMENT_SEMANTIC in item.sources for item in result)


def test_pan_semantics_removes_generic_date_noise_when_dob_exists() -> None:
    dob = _candidate(
        entity_type=EntityType.DATE_OF_BIRTH,
        value="01/02/2000",
        confidence=0.97,
        source=DetectorSource.STRUCTURED_PATTERN,
    )

    generic_date = dob.model_copy(
        update={
            "entity_type": (EntityType.DATE_TIME),
            "confidence": 0.85,
            "sources": [DetectorSource.PRESIDIO],
        }
    )

    result = reconcile_identity_document_candidates(
        document_type="pan_card",
        pages=[_page()],
        candidates=[
            dob,
            generic_date,
        ],
    )

    assert [item.entity_type for item in result] == [EntityType.DATE_OF_BIRTH]


def test_pan_semantics_removes_weak_unanchored_contextual_noise() -> None:
    primary = _candidate(
        entity_type=EntityType.PERSON_NAME,
        value="Priya Raman",
    )

    unrelated_person = DetectionCandidate(
        entity_type=EntityType.PERSON_NAME,
        page_number=1,
        text="Income Tax Department",
        start=_TEXT.index("Income Tax Department"),
        end=_TEXT.index("Income Tax Department") + len("Income Tax Department"),
        bbox=NormalizedBoundingBox(
            x0=0.1,
            y0=0.1,
            x1=0.3,
            y1=0.15,
        ),
        confidence=0.75,
        sources=[DetectorSource.CONTEXTUAL_NER],
    )

    organization = unrelated_person.model_copy(update={"entity_type": (EntityType.ORGANIZATION)})

    location = _candidate(
        entity_type=EntityType.LOCATION,
        value="Chennai",
    )

    result = reconcile_identity_document_candidates(
        document_type="pan_card",
        pages=[_page()],
        candidates=[
            primary,
            unrelated_person,
            organization,
            location,
        ],
    )

    assert len(result) == 1
    assert result[0].entity_type is EntityType.PERSON_NAME
