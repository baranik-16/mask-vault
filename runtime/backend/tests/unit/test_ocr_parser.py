"""Unit tests for PaddleOCR result normalization and mixed-text merging."""

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.ocr.merge import merge_text_spans
from mask_vault.modules.document_intelligence.ocr.paddle_engine import (
    parse_paddle_prediction,
)


def test_parses_paddle_prediction_into_normalized_spans() -> None:
    payload = {
        "rec_texts": ["Account Number", "Low confidence"],
        "rec_scores": [0.97, 0.20],
        "rec_boxes": [[100, 50, 400, 100], [10, 10, 80, 30]],
    }

    spans = parse_paddle_prediction(
        payload,
        width=1000,
        height=500,
        min_confidence=0.55,
    )

    assert len(spans) == 1
    assert spans[0].text == "Account Number"
    assert spans[0].source is TextSource.OCR
    assert spans[0].granularity is TextGranularity.LINE
    assert spans[0].bbox.x0 == 0.1
    assert spans[0].bbox.y1 == 0.2


def test_merge_prefers_overlapping_native_text() -> None:
    native = [
        ExtractedTextSpan(
            text="Account",
            bbox=NormalizedBoundingBox(x0=0.1, y0=0.1, x1=0.2, y1=0.15),
            confidence=1.0,
            source=TextSource.NATIVE_PDF,
            granularity=TextGranularity.WORD,
        ),
        ExtractedTextSpan(
            text="Number",
            bbox=NormalizedBoundingBox(x0=0.21, y0=0.1, x1=0.32, y1=0.15),
            confidence=1.0,
            source=TextSource.NATIVE_PDF,
            granularity=TextGranularity.WORD,
        ),
    ]
    ocr = [
        ExtractedTextSpan(
            text="Account Number",
            bbox=NormalizedBoundingBox(x0=0.09, y0=0.09, x1=0.33, y1=0.16),
            confidence=0.96,
            source=TextSource.OCR,
            granularity=TextGranularity.LINE,
        )
    ]

    merged = merge_text_spans(native, ocr)

    assert len(merged) == 2
    assert all(span.source is TextSource.NATIVE_PDF for span in merged)
