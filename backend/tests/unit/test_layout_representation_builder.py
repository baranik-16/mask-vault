"""Tests for deterministic document layout representation."""

from uuid import UUID

import pytest

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    ExtractionManifest,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.layout.builder import (
    LayoutRepresentationBuilder,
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
) -> PageExtraction:
    return PageExtraction(
        page_number=1,
        width=595.0,
        height=842.0,
        source_coordinate_unit="points",
        content_kind=(PageContentKind.NATIVE_TEXT),
        image_coverage_ratio=0.0,
        text_spans=spans,
        render_required=False,
    )


def test_builds_visual_lines_and_reading_order() -> None:
    page = _page(
        [
            _span(
                "World",
                x0=0.30,
                y0=0.10,
                x1=0.40,
                y1=0.13,
            ),
            _span(
                "Second",
                x0=0.10,
                y0=0.20,
                x1=0.22,
                y1=0.23,
            ),
            _span(
                "Hello",
                x0=0.10,
                y0=0.10,
                x1=0.20,
                y1=0.13,
            ),
        ]
    )

    result = LayoutRepresentationBuilder().build_page(page)

    assert len(result.tokens) == 3
    assert len(result.lines) == 2

    assert [token.text for token in result.tokens] == [
        "Hello",
        "World",
        "Second",
    ]

    assert [token.reading_order for token in result.tokens] == [0, 1, 2]

    assert result.lines[0].text == ("Hello World")

    assert result.lines[0].token_indices == [
        0,
        1,
    ]

    assert result.lines[1].text == "Second"
    assert result.lines[1].token_indices == [2]


def test_preserves_original_source_span_indices() -> None:
    page = _page(
        [
            _span(
                "Right",
                x0=0.50,
                y0=0.10,
                x1=0.60,
                y1=0.13,
            ),
            _span(
                "Left",
                x0=0.10,
                y0=0.10,
                x1=0.20,
                y1=0.13,
            ),
        ]
    )

    result = LayoutRepresentationBuilder().build_page(page)

    assert result.tokens[0].text == "Left"
    assert result.tokens[0].source_span_index == 1

    assert result.tokens[1].text == "Right"
    assert result.tokens[1].source_span_index == 0


def test_calculates_normalized_spatial_features() -> None:
    page = _page(
        [
            _span(
                "Token",
                x0=0.10,
                y0=0.20,
                x1=0.30,
                y1=0.40,
            )
        ]
    )

    result = LayoutRepresentationBuilder().build_page(page)

    spatial = result.tokens[0].spatial

    assert spatial.width == pytest.approx(0.20)
    assert spatial.height == pytest.approx(0.20)
    assert spatial.center_x == pytest.approx(0.20)
    assert spatial.center_y == pytest.approx(0.30)
    assert spatial.area == pytest.approx(0.04)
    assert spatial.aspect_ratio == pytest.approx(1.0)


def test_ignores_empty_and_invalid_spans() -> None:
    page = _page(
        [
            _span(
                "Valid",
                x0=0.10,
                y0=0.10,
                x1=0.20,
                y1=0.13,
            ),
            _span(
                "   ",
                x0=0.30,
                y0=0.10,
                x1=0.40,
                y1=0.13,
            ),
            _span(
                "Invalid",
                x0=0.60,
                y0=0.10,
                x1=0.50,
                y1=0.13,
            ),
        ]
    )

    result = LayoutRepresentationBuilder().build_page(page)

    assert len(result.tokens) == 1
    assert result.tokens[0].text == "Valid"


def test_builds_manifest_without_changing_document_identity() -> None:
    document_id = UUID("11111111-1111-1111-1111-111111111111")

    manifest = ExtractionManifest(
        document_id=document_id,
        media_type="application/pdf",
        pages=[
            _page(
                [
                    _span(
                        "Account",
                        x0=0.10,
                        y0=0.10,
                        x1=0.20,
                        y1=0.13,
                    )
                ]
            )
        ],
    )

    result = LayoutRepresentationBuilder().build_manifest(manifest)

    assert result.document_id == document_id
    assert result.schema_version == "1.0"
    assert len(result.pages) == 1
    assert result.pages[0].tokens[0].text == ("Account")
