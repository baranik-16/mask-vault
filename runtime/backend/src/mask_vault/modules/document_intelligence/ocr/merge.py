"""Merge OCR and native text without duplicating mixed-content page text."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from mask_vault.modules.document_intelligence.extraction.types import ExtractedTextSpan

_NORMALIZE_PATTERN = re.compile(r"[^a-z0-9]+")


def merge_text_spans(
    native_spans: list[ExtractedTextSpan],
    ocr_spans: list[ExtractedTextSpan],
) -> list[ExtractedTextSpan]:
    """Prefer exact native text while retaining OCR-only regions.

    Mixed PDFs often contain both selectable text and a large raster image. OCR is
    still valuable for text visible only in the raster region, but blindly appending
    OCR output would duplicate selectable text. We therefore suppress OCR spans whose
    geometry and normalized text substantially agree with overlapping native spans.
    """

    merged = list(native_spans)
    for ocr_span in ocr_spans:
        if not _duplicates_native_text(ocr_span, native_spans):
            merged.append(ocr_span)

    return sorted(
        merged,
        key=lambda span: (
            round(span.bbox.y0, 4),
            round(span.bbox.x0, 4),
            span.source.value,
        ),
    )


def _duplicates_native_text(
    ocr_span: ExtractedTextSpan,
    native_spans: list[ExtractedTextSpan],
) -> bool:
    overlaps = [
        span
        for span in native_spans
        if _intersection_over_smaller(ocr_span, span) >= 0.55
    ]
    if not overlaps:
        return False

    overlaps.sort(key=lambda span: (span.bbox.x0, span.bbox.y0))
    native_phrase = " ".join(span.text for span in overlaps)
    native_normalized = _normalize(native_phrase)
    ocr_normalized = _normalize(ocr_span.text)

    if not native_normalized or not ocr_normalized:
        return False

    if ocr_normalized in native_normalized or native_normalized in ocr_normalized:
        return True

    return SequenceMatcher(None, ocr_normalized, native_normalized).ratio() >= 0.72


def _intersection_over_smaller(
    left: ExtractedTextSpan,
    right: ExtractedTextSpan,
) -> float:
    x0 = max(left.bbox.x0, right.bbox.x0)
    y0 = max(left.bbox.y0, right.bbox.y0)
    x1 = min(left.bbox.x1, right.bbox.x1)
    y1 = min(left.bbox.y1, right.bbox.y1)
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)

    left_area = max((left.bbox.x1 - left.bbox.x0) * (left.bbox.y1 - left.bbox.y0), 1e-9)
    right_area = max(
        (right.bbox.x1 - right.bbox.x0) * (right.bbox.y1 - right.bbox.y0),
        1e-9,
    )
    return intersection / min(left_area, right_area)


def _normalize(text: str) -> str:
    return _NORMALIZE_PATTERN.sub("", text.lower())
