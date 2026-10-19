"""Regression tests for identity-document redaction reconciliation."""

from __future__ import annotations

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.pii.merge import (
    merge_detection_candidates,
)
from mask_vault.modules.document_intelligence.pii.structured import (
    StructuredPatternDetector,
)
from mask_vault.modules.document_intelligence.pii.text_index import (
    PageTextIndex,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)


def _candidate(
    *,
    entity_type: EntityType,
    text: str,
    start: int,
    end: int,
    confidence: float,
    source: DetectorSource,
) -> DetectionCandidate:
    return DetectionCandidate(
        entity_type=entity_type,
        page_number=1,
        text=text,
        start=start,
        end=end,
        bbox=NormalizedBoundingBox(
            x0=0.20,
            y0=0.20,
            x1=0.45,
            y1=0.24,
        ),
        confidence=confidence,
        sources=[source],
    )


def _index(
    text: str,
) -> PageTextIndex:
    page = PageExtraction(
        page_number=1,
        width=1200,
        height=800,
        source_coordinate_unit="pixels",
        content_kind=PageContentKind.IMAGE_ONLY,
        image_coverage_ratio=1.0,
        text_spans=[
            ExtractedTextSpan(
                text=text,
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

    return PageTextIndex.from_page(page)


def test_pan_identifier_suppresses_overlapping_generic_date() -> None:
    pan = _candidate(
        entity_type=EntityType.PAN_NUMBER,
        text="ABCPD1234E",
        start=20,
        end=30,
        confidence=0.99,
        source=DetectorSource.STRUCTURED_PATTERN,
    )

    false_date = _candidate(
        entity_type=EntityType.DATE_TIME,
        text="ABCPD1234E",
        start=20,
        end=30,
        confidence=0.60,
        source=DetectorSource.PRESIDIO,
    )

    merged = merge_detection_candidates(
        [
            false_date,
            pan,
        ]
    )

    assert [item.entity_type for item in merged] == [EntityType.PAN_NUMBER]


def test_passport_identifier_suppresses_overlapping_generic_date() -> None:
    passport = _candidate(
        entity_type=EntityType.PASSPORT_NUMBER,
        text="N1234567",
        start=30,
        end=38,
        confidence=0.97,
        source=DetectorSource.STRUCTURED_PATTERN,
    )

    false_date = _candidate(
        entity_type=EntityType.DATE_TIME,
        text="N1234567",
        start=30,
        end=38,
        confidence=0.60,
        source=DetectorSource.PRESIDIO,
    )

    merged = merge_detection_candidates(
        [
            false_date,
            passport,
        ]
    )

    assert [item.entity_type for item in merged] == [EntityType.PASSPORT_NUMBER]


def test_labeled_person_suppresses_same_range_contextual_location() -> None:
    person = _candidate(
        entity_type=EntityType.PERSON_NAME,
        text="Ananya",
        start=40,
        end=46,
        confidence=0.92,
        source=DetectorSource.LAYOUT_RELATION,
    )

    false_location = _candidate(
        entity_type=EntityType.LOCATION,
        text="Ananya",
        start=40,
        end=46,
        confidence=0.75,
        source=DetectorSource.CONTEXTUAL_NER,
    )

    merged = merge_detection_candidates(
        [
            false_location,
            person,
        ]
    )

    assert [item.entity_type for item in merged] == [EntityType.PERSON_NAME]


def test_passport_number_propagates_exact_repeat_after_context_anchor() -> None:
    filler = "UNRELATED TEXT " * 12

    text = (
        "Passport Number N1234567 " + filler + "P<INDIYER<<ANANYA<<<<<<<<<<<<<< " + "N1234567<7IND"
    )

    detections = StructuredPatternDetector().detect(_index(text))

    passports = [item for item in detections if (item.entity_type is EntityType.PASSPORT_NUMBER)]

    assert len(passports) == 2


def test_passport_shape_without_context_does_not_anchor_repeats() -> None:
    filler = "UNRELATED TEXT " * 12

    text = "Reference N1234567 " + filler + "N1234567"

    detections = StructuredPatternDetector().detect(_index(text))

    passports = [item for item in detections if (item.entity_type is EntityType.PASSPORT_NUMBER)]

    assert passports == []
