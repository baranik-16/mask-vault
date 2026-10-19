"""Tests for PAN document-field semantic reconciliation."""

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
from mask_vault.modules.document_intelligence.pii.text_index import (
    PageTextIndex,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)


def _span(
    text: str,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> ExtractedTextSpan:
    return ExtractedTextSpan(
        text=text,
        bbox=NormalizedBoundingBox(
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
        ),
        confidence=0.99,
        source=TextSource.OCR,
        granularity=(TextGranularity.LINE),
    )


def _page() -> PageExtraction:
    return PageExtraction(
        page_number=1,
        width=1000,
        height=1400,
        source_coordinate_unit="pixels",
        content_kind=(PageContentKind.IMAGE_ONLY),
        image_coverage_ratio=1.0,
        text_spans=[
            _span(
                "INCOME TAX DEPARTMENT",
                x0=0.10,
                y0=0.06,
                x1=0.40,
                y1=0.09,
            ),
            _span(
                "Name",
                x0=0.10,
                y0=0.20,
                x1=0.20,
                y1=0.23,
            ),
            _span(
                "Priya Raman",
                x0=0.38,
                y0=0.20,
                x1=0.55,
                y1=0.23,
            ),
            _span(
                "Father's Name",
                x0=0.10,
                y0=0.26,
                x1=0.28,
                y1=0.29,
            ),
            _span(
                "Ravi Raman",
                x0=0.38,
                y0=0.26,
                x1=0.55,
                y1=0.29,
            ),
            _span(
                "Date of Birth",
                x0=0.10,
                y0=0.32,
                x1=0.25,
                y1=0.35,
            ),
            _span(
                "01/02/2000",
                x0=0.38,
                y0=0.32,
                x1=0.50,
                y1=0.35,
            ),
            _span(
                "Permanent Account Number",
                x0=0.10,
                y0=0.38,
                x1=0.32,
                y1=0.41,
            ),
            _span(
                "ABCPD1234E",
                x0=0.38,
                y0=0.38,
                x1=0.52,
                y1=0.41,
            ),
            _span(
                "Government instructions",
                x0=0.10,
                y0=0.65,
                x1=0.45,
                y1=0.68,
            ),
        ],
        render_required=True,
    )


def _candidate(
    page: PageExtraction,
    *,
    entity_type: EntityType,
    text: str,
    confidence: float = 0.75,
    source: DetectorSource = (DetectorSource.CONTEXTUAL_NER),
) -> DetectionCandidate:
    index = PageTextIndex.from_page(page)

    start = index.text.index(text)

    end = start + len(text)

    bbox = index.bbox_for_range(
        start,
        end,
    )

    assert bbox is not None

    return DetectionCandidate(
        entity_type=entity_type,
        page_number=1,
        text=text,
        start=start,
        end=end,
        bbox=bbox,
        confidence=confidence,
        sources=[source],
    )


def test_pan_resolves_holder_and_parent_from_field_geometry() -> None:
    page = _page()

    result = reconcile_identity_document_candidates(
        document_type="pan_card",
        pages=[page],
        candidates=[],
    )

    people = [
        item
        for item in result
        if item.entity_type
        in {
            EntityType.PERSON_NAME,
            EntityType.SECONDARY_PERSON_NAME,
        }
    ]

    assert len(people) == 2

    assert [item.entity_type for item in people] == [
        EntityType.PERSON_NAME,
        EntityType.SECONDARY_PERSON_NAME,
    ]

    assert all(item.sources == [DetectorSource.DOCUMENT_SEMANTIC] for item in people)


def test_pan_drops_weak_false_person_regions_when_fields_are_resolved() -> None:
    page = _page()

    false_header = _candidate(
        page,
        entity_type=(EntityType.PERSON_NAME),
        text="INCOME TAX DEPARTMENT",
    )

    false_instruction = _candidate(
        page,
        entity_type=(EntityType.PERSON_NAME),
        text="Government instructions",
    )

    result = reconcile_identity_document_candidates(
        document_type="pan_card",
        pages=[page],
        candidates=[
            false_header,
            false_instruction,
        ],
    )

    people = [
        item
        for item in result
        if item.entity_type
        in {
            EntityType.PERSON_NAME,
            EntityType.SECONDARY_PERSON_NAME,
        }
    ]

    assert len(people) == 2

    assert all(DetectorSource.DOCUMENT_SEMANTIC in item.sources for item in people)


def test_pan_removes_generic_date_org_and_location_noise() -> None:
    page = _page()

    dob = _candidate(
        page,
        entity_type=(EntityType.DATE_OF_BIRTH),
        text="01/02/2000",
        confidence=0.97,
        source=(DetectorSource.STRUCTURED_PATTERN),
    )

    date_time = dob.model_copy(
        update={
            "entity_type": (EntityType.DATE_TIME),
            "confidence": 0.80,
            "sources": [DetectorSource.PRESIDIO],
        }
    )

    organization = _candidate(
        page,
        entity_type=(EntityType.ORGANIZATION),
        text="INCOME TAX DEPARTMENT",
    )

    location = _candidate(
        page,
        entity_type=(EntityType.LOCATION),
        text="Government instructions",
    )

    result = reconcile_identity_document_candidates(
        document_type="pan_card",
        pages=[page],
        candidates=[
            dob,
            date_time,
            organization,
            location,
        ],
    )

    entity_types = {item.entity_type for item in result}

    assert EntityType.DATE_OF_BIRTH in entity_types

    assert EntityType.DATE_TIME not in entity_types

    assert EntityType.ORGANIZATION not in entity_types

    assert EntityType.LOCATION not in entity_types


def test_non_pan_document_is_not_changed() -> None:
    page = _page()

    candidate = _candidate(
        page,
        entity_type=(EntityType.PERSON_NAME),
        text="Priya Raman",
    )

    result = reconcile_identity_document_candidates(
        document_type="passport",
        pages=[page],
        candidates=[candidate],
    )

    assert result == [candidate]
