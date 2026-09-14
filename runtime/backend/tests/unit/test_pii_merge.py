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
