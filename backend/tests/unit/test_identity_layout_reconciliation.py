"""ID-card layout and reconciliation regression tests."""

from __future__ import annotations

import pytest

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.layout.entity_evidence import (
    _entity_type_for_label,
)
from mask_vault.modules.document_intelligence.pii.merge import (
    merge_detection_candidates,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)


@pytest.mark.parametrize(
    "label",
    [
        "Name:",
        "Full Name:",
        "Surname:",
        "Given Names:",
        "Given Name:",
        "Forenames:",
        "Cardholder Name:",
        "Holder Name:",
    ],
)
def test_identity_holder_labels_map_to_person_name(
    label: str,
) -> None:
    assert _entity_type_for_label(label) == EntityType.PERSON_NAME


@pytest.mark.parametrize(
    "label",
    [
        "Father's Name:",
        "Father Name:",
        "Mother's Name:",
        "Mother Name:",
        "Spouse Name:",
        "Guardian Name:",
        "Parent Name:",
    ],
)
def test_related_person_labels_are_distinct(
    label: str,
) -> None:
    assert _entity_type_for_label(label) == EntityType.SECONDARY_PERSON_NAME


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
            x1=0.40,
            y1=0.25,
        ),
        confidence=confidence,
        sources=[source],
    )


def test_date_of_birth_suppresses_overlapping_generic_date() -> None:
    dob = _candidate(
        entity_type=EntityType.DATE_OF_BIRTH,
        text="01/02/2000",
        start=20,
        end=30,
        confidence=0.97,
        source=DetectorSource.STRUCTURED_PATTERN,
    )

    generic_date = _candidate(
        entity_type=EntityType.DATE_TIME,
        text="01/02/2000",
        start=20,
        end=30,
        confidence=0.85,
        source=DetectorSource.PRESIDIO,
    )

    merged = merge_detection_candidates(
        [
            generic_date,
            dob,
        ]
    )

    assert [item.entity_type for item in merged] == [EntityType.DATE_OF_BIRTH]


def test_related_name_overrides_generic_person_detection() -> None:
    generic = _candidate(
        entity_type=EntityType.PERSON_NAME,
        text="Rohan Patel",
        start=50,
        end=61,
        confidence=0.75,
        source=DetectorSource.CONTEXTUAL_NER,
    )

    related = _candidate(
        entity_type=EntityType.SECONDARY_PERSON_NAME,
        text="Rohan Patel",
        start=50,
        end=61,
        confidence=0.92,
        source=DetectorSource.LAYOUT_RELATION,
    )

    merged = merge_detection_candidates(
        [
            generic,
            related,
        ]
    )

    assert [item.entity_type for item in merged] == [EntityType.SECONDARY_PERSON_NAME]
