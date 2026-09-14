"""Tests for duplicate evidence merging within the structured PII layer."""

from mask_vault.modules.document_intelligence.extraction.types import NormalizedBoundingBox
from mask_vault.modules.document_intelligence.pii.merge import merge_detection_candidates
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)


def test_merge_combines_same_entity_from_two_detectors() -> None:
    first = DetectionCandidate(
        entity_type=EntityType.IBAN,
        page_number=1,
        text="GB29 NWBK 6016 1331 9268 19",
        start=10,
        end=37,
        bbox=NormalizedBoundingBox(x0=0.1, y0=0.2, x1=0.5, y1=0.24),
        confidence=0.99,
        sources=[DetectorSource.STRUCTURED_PATTERN],
    )
    second = DetectionCandidate(
        entity_type=EntityType.IBAN,
        page_number=1,
        text="GB29 NWBK 6016 1331 9268 19",
        start=10,
        end=37,
        bbox=NormalizedBoundingBox(x0=0.1, y0=0.2, x1=0.5, y1=0.24),
        confidence=0.95,
        sources=[DetectorSource.PRESIDIO],
    )

    merged = merge_detection_candidates([first, second])

    assert len(merged) == 1
    assert merged[0].confidence == 0.99
    assert set(merged[0].sources) == {
        DetectorSource.STRUCTURED_PATTERN,
        DetectorSource.PRESIDIO,
    }


def test_merge_suppresses_date_inside_structured_identifier() -> None:
    account_number = DetectionCandidate(
        entity_type=EntityType.ACCOUNT_NUMBER,
        page_number=1,
        text="4587 2196 0341",
        start=20,
        end=34,
        bbox=NormalizedBoundingBox(x0=0.2, y0=0.3, x1=0.45, y1=0.34),
        confidence=0.88,
        sources=[DetectorSource.STRUCTURED_PATTERN],
    )
    false_date = DetectionCandidate(
        entity_type=EntityType.DATE_TIME,
        page_number=1,
        text="4587",
        start=20,
        end=24,
        bbox=NormalizedBoundingBox(x0=0.2, y0=0.3, x1=0.27, y1=0.34),
        confidence=0.85,
        sources=[DetectorSource.PRESIDIO],
    )

    merged = merge_detection_candidates([account_number, false_date])

    assert len(merged) == 1
    assert merged[0].entity_type == EntityType.ACCOUNT_NUMBER
    assert merged[0].text == "4587 2196 0341"


def test_merge_preserves_standalone_date() -> None:
    account_number = DetectionCandidate(
        entity_type=EntityType.ACCOUNT_NUMBER,
        page_number=1,
        text="4587 2196 0341",
        start=20,
        end=34,
        bbox=NormalizedBoundingBox(x0=0.2, y0=0.3, x1=0.45, y1=0.34),
        confidence=0.88,
        sources=[DetectorSource.STRUCTURED_PATTERN],
    )
    statement_date = DetectionCandidate(
        entity_type=EntityType.DATE_TIME,
        page_number=1,
        text="31 Aug 2026",
        start=60,
        end=71,
        bbox=NormalizedBoundingBox(x0=0.2, y0=0.5, x1=0.35, y1=0.54),
        confidence=0.85,
        sources=[DetectorSource.PRESIDIO],
    )

    merged = merge_detection_candidates([account_number, statement_date])

    assert len(merged) == 2

    entity_types = {candidate.entity_type for candidate in merged}

    assert EntityType.ACCOUNT_NUMBER in entity_types
    assert EntityType.DATE_TIME in entity_types
