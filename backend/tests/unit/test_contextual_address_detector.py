"""Tests for conservative contextual postal-address detection."""

from dataclasses import dataclass
from typing import cast

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.pii.contextual_address import (
    ContextualAddressDetector,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import (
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
            y0=0.2,
            x1=0.8,
            y1=0.3,
        )


def _detect(text: str):
    detector = ContextualAddressDetector(
        evidence_score=0.85,
    )

    return detector.detect(
        cast(
            PageTextIndex,
            _FakePage(
                page_number=1,
                text=text,
            ),
        )
    )


def test_detects_labeled_uk_postal_address() -> None:
    detections = _detect("Residential address: 42 King Street, Birmingham B1 1AA")

    assert len(detections) == 1

    detection = detections[0]

    assert detection.entity_type == EntityType.ADDRESS
    assert detection.text == ("42 King Street, Birmingham B1 1AA")
    assert detection.confidence == 0.85
    assert detection.sources == [DetectorSource.CONTEXTUAL_ADDRESS]


def test_detects_labeled_indian_postal_address() -> None:
    detections = _detect("Home address: 18 Lake View Road, Chennai 600028")

    assert len(detections) == 1
    assert detections[0].entity_type == EntityType.ADDRESS
    assert detections[0].text == ("18 Lake View Road, Chennai 600028")


def test_does_not_treat_account_number_as_address() -> None:
    detections = _detect("Account number: 458721960341")

    assert detections == []


def test_does_not_treat_city_alone_as_address() -> None:
    detections = _detect("Residence city: Chennai")

    assert detections == []
