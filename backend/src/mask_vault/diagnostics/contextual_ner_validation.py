"""Controlled local validation for contextual named-entity recognition."""

from __future__ import annotations

import json
from time import perf_counter

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.pii.dependencies import (
    get_contextual_ner_detector,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex

_EXPECTED = {
    ("person_name", "Alex Morgan"),
    ("organization", "Northbridge Bank"),
    ("location", "London"),
}


def _normalized_tokens(value: str) -> set[str]:
    return {
        token.strip(".,:;()[]{}").lower() for token in value.split() if token.strip(".,:;()[]{}")
    }


def _boundary_similarity(first: str, second: str) -> float:
    first_tokens = _normalized_tokens(first)
    second_tokens = _normalized_tokens(second)

    if not first_tokens or not second_tokens:
        return 0.0

    intersection = len(first_tokens & second_tokens)

    return (2 * intersection) / (len(first_tokens) + len(second_tokens))


def _boundary_aware_match(
    expected: tuple[str, str],
    predicted: tuple[str, str],
) -> bool:
    expected_type, expected_text = expected
    predicted_type, predicted_text = predicted

    if expected_type != predicted_type:
        return False

    return _boundary_similarity(expected_text, predicted_text) >= 0.80


def main() -> None:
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
                text="Account holder Alex Morgan",
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.10,
                    x1=0.35,
                    y1=0.13,
                ),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
            ),
            ExtractedTextSpan(
                granularity=TextGranularity.WORD,
                text="Issued by Northbridge Bank",
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.18,
                    x1=0.38,
                    y1=0.21,
                ),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
            ),
            ExtractedTextSpan(
                granularity=TextGranularity.WORD,
                text="Branch location London",
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.26,
                    x1=0.31,
                    y1=0.29,
                ),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
            ),
        ],
    )

    index = PageTextIndex.from_page(page)
    detector = get_contextual_ner_detector()

    started = perf_counter()
    detections = detector.detect(index)
    elapsed_ms = round((perf_counter() - started) * 1000)

    predicted = {(item.entity_type.value, item.text) for item in detections}
    boundary_matched_expected: set[tuple[str, str]] = set()
    boundary_matched_predicted: set[tuple[str, str]] = set()

    for expected_item in _EXPECTED:
        for predicted_item in predicted:
            if predicted_item in boundary_matched_predicted:
                continue

            if _boundary_aware_match(expected_item, predicted_item):
                boundary_matched_expected.add(expected_item)
                boundary_matched_predicted.add(predicted_item)
                break

    boundary_true_positive = len(boundary_matched_expected)
    boundary_false_positive = len(predicted - boundary_matched_predicted)
    boundary_false_negative = len(_EXPECTED - boundary_matched_expected)

    boundary_precision = (
        boundary_true_positive / (boundary_true_positive + boundary_false_positive)
        if boundary_true_positive + boundary_false_positive
        else 0.0
    )

    boundary_recall = (
        boundary_true_positive / (boundary_true_positive + boundary_false_negative)
        if boundary_true_positive + boundary_false_negative
        else 0.0
    )

    boundary_f1 = (
        2 * boundary_precision * boundary_recall / (boundary_precision + boundary_recall)
        if boundary_precision + boundary_recall
        else 0.0
    )
    false_positives = predicted - _EXPECTED
    false_negatives = _EXPECTED - predicted
    true_positive = len(_EXPECTED & predicted)
    false_positive = len(predicted - _EXPECTED)
    false_negative = len(_EXPECTED - predicted)

    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    result = {
        "dataset": "synthetic_internal_contextual_ner_smoke_set",
        "expected_entity_count": len(_EXPECTED),
        "predicted_entity_count": len(predicted),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "elapsed_ms": elapsed_ms,
        "expected": [
            {
                "entity_type": entity_type,
                "text": text,
            }
            for entity_type, text in sorted(_EXPECTED)
        ],
        "predicted": [
            {
                "entity_type": entity_type,
                "text": text,
            }
            for entity_type, text in sorted(predicted)
        ],
        "false_positives": [
            {
                "entity_type": entity_type,
                "text": text,
            }
            for entity_type, text in sorted(false_positives)
        ],
        "false_negatives": [
            {
                "entity_type": entity_type,
                "text": text,
            }
            for entity_type, text in sorted(false_negatives)
        ],
        "scope_note": (
            "Controlled synthetic engineering validation only; "
            "not a real-world contextual NER performance claim."
        ),
        "boundary_aware": {
            "threshold": 0.80,
            "true_positive": boundary_true_positive,
            "false_positive": boundary_false_positive,
            "false_negative": boundary_false_negative,
            "precision": round(boundary_precision, 6),
            "recall": round(boundary_recall, 6),
            "f1": round(boundary_f1, 6),
        },
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
