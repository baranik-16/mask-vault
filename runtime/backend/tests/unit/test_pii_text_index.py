"""Tests for reconstructed page text and coordinate mapping."""

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex


def test_text_index_maps_character_range_to_union_bbox() -> None:
    page = PageExtraction(
        page_number=1,
        width=600,
        height=800,
        source_coordinate_unit="pdf_points",
        content_kind=PageContentKind.NATIVE_TEXT,
        image_coverage_ratio=0.0,
        text_spans=[
            ExtractedTextSpan(
                text="Account number",
                bbox=NormalizedBoundingBox(x0=0.1, y0=0.1, x1=0.3, y1=0.13),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
                granularity=TextGranularity.WORD,
            ),
            ExtractedTextSpan(
                text="4587 2196 0341",
                bbox=NormalizedBoundingBox(x0=0.32, y0=0.1, x1=0.5, y1=0.13),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
                granularity=TextGranularity.WORD,
            ),
        ],
        render_required=False,
    )

    index = PageTextIndex.from_page(page)
    start = index.text.index("4587")
    bbox = index.bbox_for_range(start, len(index.text))

    assert index.text == "Account number 4587 2196 0341"
    assert bbox is not None
    assert bbox.x0 == 0.32
    assert bbox.x1 == 0.5
