"""Tests for contextual NER evidence reconciliation."""

from dataclasses import dataclass
from typing import cast

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.pii.ner_reconciliation import (
    reconcile_contextual_ner_candidates,
)
from mask_vault.modules.document_intelligence.pii.text_index import (
    PageTextIndex,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)


@dataclass(frozen=True)
class _FakePage:
    page_number: int
    text: str

    def bbox_for_range(
        self,
        start: int,
        end: int,
    ) -> NormalizedBoundingBox | None:
        if start < 0 or end <= start or end > len(self.text):
            return None

        return NormalizedBoundingBox(
            x0=0.1,
            y0=0.1,
            x1=0.8,
            y1=0.2,
        )


def _candidate(
    text: str,
    entity_type: EntityType,
) -> tuple[PageTextIndex, DetectionCandidate]:
    page = cast(
        PageTextIndex,
        _FakePage(
            page_number=1,
            text=text,
        ),
    )

    return (
        page,
        DetectionCandidate(
            entity_type=entity_type,
            page_number=1,
            text=text,
            start=0,
            end=len(text),
            bbox=NormalizedBoundingBox(
                x0=0.1,
                y0=0.1,
                x1=0.8,
                y1=0.2,
            ),
            confidence=0.75,
            sources=[DetectorSource.CONTEXTUAL_NER],
        ),
    )


def test_trims_person_field_label() -> None:
    page, candidate = _candidate(
        "Applicant Meera Krishnan",
        EntityType.PERSON_NAME,
    )

    result = reconcile_contextual_ner_candidates(
        page,
        [candidate],
    )

    assert len(result) == 1
    assert result[0].entity_type == EntityType.PERSON_NAME
    assert result[0].text == "Meera Krishnan"


def test_trims_organization_field_label() -> None:
    page, candidate = _candidate(
        "Employer Barclays Bank PLC",
        EntityType.ORGANIZATION,
    )

    result = reconcile_contextual_ner_candidates(
        page,
        [candidate],
    )

    assert len(result) == 1
    assert result[0].entity_type == EntityType.ORGANIZATION
    assert result[0].text == "Barclays Bank PLC"


def test_reclassifies_organization_under_location_context() -> None:
    text = "Campus located in Coventry"

    page = cast(
        PageTextIndex,
        _FakePage(
            page_number=1,
            text=text,
        ),
    )

    start = text.index("Coventry")

    candidate = DetectionCandidate(
        entity_type=EntityType.ORGANIZATION,
        page_number=1,
        text="Coventry",
        start=start,
        end=start + len("Coventry"),
        bbox=NormalizedBoundingBox(
            x0=0.5,
            y0=0.1,
            x1=0.8,
            y1=0.2,
        ),
        confidence=0.75,
        sources=[DetectorSource.CONTEXTUAL_NER],
    )

    result = reconcile_contextual_ner_candidates(
        page,
        [candidate],
    )

    assert len(result) == 1
    assert result[0].entity_type == EntityType.LOCATION
    assert result[0].text == "Coventry"


def test_suppresses_unsupported_organization_prediction() -> None:
    text = "Apple was placed on the desk"

    page = cast(
        PageTextIndex,
        _FakePage(
            page_number=1,
            text=text,
        ),
    )

    candidate = DetectionCandidate(
        entity_type=EntityType.ORGANIZATION,
        page_number=1,
        text="Apple",
        start=0,
        end=len("Apple"),
        bbox=NormalizedBoundingBox(
            x0=0.1,
            y0=0.1,
            x1=0.2,
            y1=0.2,
        ),
        confidence=0.75,
        sources=[DetectorSource.CONTEXTUAL_NER],
    )

    result = reconcile_contextual_ner_candidates(
        page,
        [candidate],
    )

    assert result == []


def test_preserves_supported_organization_prediction() -> None:
    text = "Northbridge Bank"

    page, candidate = _candidate(
        text,
        EntityType.ORGANIZATION,
    )

    result = reconcile_contextual_ner_candidates(
        page,
        [candidate],
    )

    assert len(result) == 1
    assert result[0].entity_type == EntityType.ORGANIZATION
    assert result[0].text == "Northbridge Bank"
