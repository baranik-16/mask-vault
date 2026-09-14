"""Tests for local contextual NER coordinate mapping."""

from dataclasses import dataclass

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.pii.contextual_ner import (
    ContextualNerDetector,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import (
    DetectorSource,
    EntityType,
)


@dataclass
class _FakeEntity:
    text: str
    label_: str
    start_char: int
    end_char: int


@dataclass
class _FakeDocument:
    ents: list[_FakeEntity]


class _FakeNlp:
    def __call__(self, text: str) -> _FakeDocument:
        person = "Alex Morgan"
        organization = "Northbridge Bank"
        location = "London"

        return _FakeDocument(
            ents=[
                _FakeEntity(
                    text=person,
                    label_="PERSON",
                    start_char=text.index(person),
                    end_char=text.index(person) + len(person),
                ),
                _FakeEntity(
                    text=organization,
                    label_="ORG",
                    start_char=text.index(organization),
                    end_char=text.index(organization) + len(organization),
                ),
                _FakeEntity(
                    text=location,
                    label_="GPE",
                    start_char=text.index(location),
                    end_char=text.index(location) + len(location),
                ),
            ]
        )


def _build_page_index() -> PageTextIndex:
    page = PageExtraction(
        render_required=False,
        page_number=1,
        width=1000.0,
        height=1400.0,
        source_coordinate_unit="points",
        content_kind=PageContentKind.NATIVE_TEXT,
        image_coverage_ratio=0.0,
        text_spans=[
            ExtractedTextSpan(
                granularity=TextGranularity.WORD,
                text="Alex Morgan",
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.10,
                    x1=0.20,
                    y1=0.13,
                ),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
            ),
            ExtractedTextSpan(
                granularity=TextGranularity.WORD,
                text="Northbridge Bank",
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.20,
                    x1=0.28,
                    y1=0.23,
                ),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
            ),
            ExtractedTextSpan(
                granularity=TextGranularity.WORD,
                text="London",
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.30,
                    x1=0.16,
                    y1=0.33,
                ),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
            ),
        ],
    )

    return PageTextIndex.from_page(page)


def test_contextual_ner_maps_entities_to_shared_detection_contract() -> None:
    detector = ContextualNerDetector.__new__(ContextualNerDetector)
    detector._nlp = _FakeNlp()
    detector._evidence_score = 0.75

    detections = detector.detect(_build_page_index())

    assert len(detections) == 3

    assert [item.entity_type for item in detections] == [
        EntityType.PERSON_NAME,
        EntityType.ORGANIZATION,
        EntityType.LOCATION,
    ]

    assert all(item.sources == [DetectorSource.CONTEXTUAL_NER] for item in detections)

    assert all(item.confidence == 0.75 for item in detections)

    assert all(
        0.0 <= item.bbox.x0 <= item.bbox.x1 <= 1.0 and 0.0 <= item.bbox.y0 <= item.bbox.y1 <= 1.0
        for item in detections
    )


def test_contextual_ner_ignores_unsupported_entity_labels() -> None:
    class FakeNlpWithUnsupportedLabel:
        def __call__(self, text: str) -> _FakeDocument:
            value = "2026"

            return _FakeDocument(
                ents=[
                    _FakeEntity(
                        text=value,
                        label_="DATE",
                        start_char=text.index(value),
                        end_char=text.index(value) + len(value),
                    )
                ]
            )

    page = PageExtraction(
        render_required=False,
        page_number=1,
        width=1000.0,
        height=1400.0,
        source_coordinate_unit="points",
        content_kind=PageContentKind.NATIVE_TEXT,
        image_coverage_ratio=0.0,
        text_spans=[
            ExtractedTextSpan(
                granularity=TextGranularity.WORD,
                text="Statement year 2026",
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.10,
                    x1=0.30,
                    y1=0.13,
                ),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
            )
        ],
    )

    detector = ContextualNerDetector.__new__(ContextualNerDetector)
    detector._nlp = FakeNlpWithUnsupportedLabel()
    detector._evidence_score = 0.75

    detections = detector.detect(PageTextIndex.from_page(page))

    assert detections == []
