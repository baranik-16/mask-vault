"""Tests for deterministic label/value relationship detection."""

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.layout.builder import (
    LayoutRepresentationBuilder,
)
from mask_vault.modules.document_intelligence.layout.relations import (
    LabelValueRelationDetector,
)
from mask_vault.modules.document_intelligence.layout.types import (
    LayoutRelationType,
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
        confidence=1.0,
        source=TextSource.NATIVE_PDF,
        granularity=TextGranularity.WORD,
    )


def _page(
    spans: list[ExtractedTextSpan],
):
    extraction = PageExtraction(
        page_number=1,
        width=595.0,
        height=842.0,
        source_coordinate_unit="points",
        content_kind=(PageContentKind.NATIVE_TEXT),
        image_coverage_ratio=0.0,
        text_spans=spans,
        render_required=False,
    )

    return LayoutRepresentationBuilder().build_page(extraction)


def test_detects_same_line_label_value_relation() -> None:
    page = _page(
        [
            _span(
                "Account",
                x0=0.10,
                y0=0.10,
                x1=0.20,
                y1=0.13,
            ),
            _span(
                "holder:",
                x0=0.21,
                y0=0.10,
                x1=0.29,
                y1=0.13,
            ),
            _span(
                "Priya",
                x0=0.31,
                y0=0.10,
                x1=0.38,
                y1=0.13,
            ),
            _span(
                "Raman",
                x0=0.40,
                y0=0.10,
                x1=0.48,
                y1=0.13,
            ),
        ]
    )

    relations = LabelValueRelationDetector().detect(page)

    assert len(relations) == 1

    relation = relations[0]

    assert relation.relation_type == LayoutRelationType.LABEL_VALUE

    assert relation.label_text == ("Account holder:")

    assert relation.value_text == ("Priya Raman")

    assert relation.label_line_index == 0
    assert relation.value_line_indices == [0]


def test_collects_aligned_multiline_value() -> None:
    page = _page(
        [
            _span(
                "Address:",
                x0=0.10,
                y0=0.10,
                x1=0.20,
                y1=0.13,
            ),
            _span(
                "42",
                x0=0.31,
                y0=0.10,
                x1=0.34,
                y1=0.13,
            ),
            _span(
                "King",
                x0=0.35,
                y0=0.10,
                x1=0.41,
                y1=0.13,
            ),
            _span(
                "Street",
                x0=0.42,
                y0=0.10,
                x1=0.50,
                y1=0.13,
            ),
            _span(
                "Birmingham",
                x0=0.31,
                y0=0.15,
                x1=0.45,
                y1=0.18,
            ),
            _span(
                "B1",
                x0=0.46,
                y0=0.15,
                x1=0.50,
                y1=0.18,
            ),
            _span(
                "1AA",
                x0=0.51,
                y0=0.15,
                x1=0.56,
                y1=0.18,
            ),
        ]
    )

    relations = LabelValueRelationDetector().detect(page)

    assert len(relations) == 1

    relation = relations[0]

    assert relation.label_text == "Address:"

    assert relation.value_text == ("42 King Street Birmingham B1 1AA")

    assert relation.value_line_indices == [
        0,
        1,
    ]


def test_new_label_stops_multiline_continuation() -> None:
    page = _page(
        [
            _span(
                "Address:",
                x0=0.10,
                y0=0.10,
                x1=0.20,
                y1=0.13,
            ),
            _span(
                "42",
                x0=0.31,
                y0=0.10,
                x1=0.34,
                y1=0.13,
            ),
            _span(
                "King",
                x0=0.35,
                y0=0.10,
                x1=0.41,
                y1=0.13,
            ),
            _span(
                "Email:",
                x0=0.10,
                y0=0.15,
                x1=0.20,
                y1=0.18,
            ),
            _span(
                "person@example.com",
                x0=0.31,
                y0=0.15,
                x1=0.55,
                y1=0.18,
            ),
        ]
    )

    relations = LabelValueRelationDetector().detect(page)

    assert len(relations) == 2

    assert relations[0].label_text == ("Address:")

    assert relations[0].value_text == ("42 King")

    assert relations[1].label_text == ("Email:")

    assert relations[1].value_text == ("person@example.com")


def test_ignores_plain_text_without_label_pattern() -> None:
    page = _page(
        [
            _span(
                "Synthetic",
                x0=0.10,
                y0=0.10,
                x1=0.20,
                y1=0.13,
            ),
            _span(
                "statement",
                x0=0.21,
                y0=0.10,
                x1=0.32,
                y1=0.13,
            ),
        ]
    )

    relations = LabelValueRelationDetector().detect(page)

    assert relations == []


def test_enriches_page_without_changing_tokens() -> None:
    page = _page(
        [
            _span(
                "Employee:",
                x0=0.10,
                y0=0.10,
                x1=0.22,
                y1=0.13,
            ),
            _span(
                "Daniel",
                x0=0.31,
                y0=0.10,
                x1=0.39,
                y1=0.13,
            ),
            _span(
                "Chen",
                x0=0.40,
                y0=0.10,
                x1=0.46,
                y1=0.13,
            ),
        ]
    )

    enriched = LabelValueRelationDetector().enrich_page(page)

    assert len(enriched.tokens) == len(page.tokens)

    assert len(enriched.relations) == 1

    assert enriched.relations[0].value_text == "Daniel Chen"
