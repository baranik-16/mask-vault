"""Controlled internal validation for structured PII detection."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

from mask_vault.core.config import get_settings
from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.pii.merge import merge_detection_candidates
from mask_vault.modules.document_intelligence.pii.presidio_detector import (
    PresidioStructuredDetector,
)
from mask_vault.modules.document_intelligence.pii.structured import StructuredPatternDetector
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import EntityType

_EXPECTED = {
    (EntityType.ACCOUNT_NUMBER, "458721960341"),
    (EntityType.SORT_CODE, "209176"),
    (EntityType.IBAN, "gb29nwbk60161331926819"),
    (EntityType.CUSTOMER_ID, "cust784219"),
    (EntityType.EMAIL_ADDRESS, "alexmorganexamplecom"),
    (EntityType.PHONE_NUMBER, "447700900123"),
    (EntityType.PAYMENT_REFERENCE, "pay882013"),
}


def main() -> None:
    settings = get_settings()
    page = _synthetic_page()
    index = PageTextIndex.from_page(page)

    started = perf_counter()
    pattern = StructuredPatternDetector()
    presidio = PresidioStructuredDetector(
        language=settings.pii_language,
        spacy_model=settings.pii_spacy_model,
        min_confidence=settings.pii_min_confidence,
    )
    detections = merge_detection_candidates(pattern.detect(index) + presidio.detect(index))
    elapsed_ms = round((perf_counter() - started) * 1000)

    predicted = {
        (item.entity_type, _normalize(item.text))
        for item in detections
        if item.entity_type is not EntityType.DATE_TIME
    }
    true_positive = len(predicted & _EXPECTED)
    false_positive = len(predicted - _EXPECTED)
    false_negative = len(_EXPECTED - predicted)
    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    f1 = _safe_divide(2 * precision * recall, precision + recall)

    per_type: dict[str, dict[str, int | float]] = {}
    for entity_type in sorted({kind for kind, _ in _EXPECTED}, key=lambda item: item.value):
        expected_type = {value for kind, value in _EXPECTED if kind is entity_type}
        predicted_type = {value for kind, value in predicted if kind is entity_type}
        tp = len(expected_type & predicted_type)
        fp = len(predicted_type - expected_type)
        fn = len(expected_type - predicted_type)
        type_precision = _safe_divide(tp, tp + fp)
        type_recall = _safe_divide(tp, tp + fn)
        per_type[entity_type.value] = {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": round(type_precision, 6),
            "recall": round(type_recall, 6),
            "f1": round(
                _safe_divide(
                    2 * type_precision * type_recall,
                    type_precision + type_recall,
                ),
                6,
            ),
        }

    report = {
        "dataset": "synthetic_internal_structured_pii_smoke_set",
        "sample_pages": 1,
        "expected_entity_count": len(_EXPECTED),
        "predicted_entity_count": len(predicted),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "per_entity_type": per_type,
        "elapsed_ms": elapsed_ms,
        "scope_note": (
            "Controlled synthetic engineering validation only; these figures are not "
            "real-world PII-detection performance claims."
        ),
    }
    output = Path("../runtime/diagnostics/pii_validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {output.resolve()}")


def _synthetic_page() -> PageExtraction:
    lines = [
        "Account number 4587 2196 0341",
        "Sort code 20-91-76",
        "IBAN GB29 NWBK 6016 1331 9268 19",
        "Customer ID CUST-784219",
        "Email alex.morgan@example.com",
        "Phone +44 7700 900123",
        "Payment reference PAY-882013",
        "Statement date 31 Aug 2026",
    ]
    spans = []
    for index, line in enumerate(lines):
        y0 = 0.08 + index * 0.08
        spans.append(
            ExtractedTextSpan(
                text=line,
                bbox=NormalizedBoundingBox(x0=0.08, y0=y0, x1=0.78, y1=y0 + 0.035),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
                granularity=TextGranularity.LINE,
            )
        )
    return PageExtraction(
        page_number=1,
        width=612,
        height=792,
        source_coordinate_unit="pdf_points",
        content_kind=PageContentKind.NATIVE_TEXT,
        image_coverage_ratio=0.0,
        text_spans=spans,
        render_required=False,
    )


def _normalize(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


if __name__ == "__main__":
    main()
