"""Controlled evaluation for contextual postal-address detection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter
from typing import cast

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.pii.dependencies import (
    get_contextual_address_detector,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """One controlled postal-address detection example."""

    case_id: str
    text: str
    expected: str | None


@dataclass(frozen=True, slots=True)
class _SyntheticPage:
    """Minimal page contract for semantic address evaluation."""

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
            x0=0.10,
            y0=0.10,
            x1=0.90,
            y1=0.20,
        )


_CASES = (
    # UK positive cases
    EvaluationCase(
        case_id="uk_01",
        text="Residential address: 42 King Street, Birmingham B1 1AA",
        expected="42 King Street, Birmingham B1 1AA",
    ),
    EvaluationCase(
        case_id="uk_02",
        text="Mailing address: 12 Station Road, Leamington Spa CV31 3QA",
        expected="12 Station Road, Leamington Spa CV31 3QA",
    ),
    EvaluationCase(
        case_id="uk_03",
        text="Correspondence address: 8 High Street, London SW1A 1AA",
        expected="8 High Street, London SW1A 1AA",
    ),
    EvaluationCase(
        case_id="uk_04",
        text="Registered address: 221B Baker Street, London NW1 6XE",
        expected="221B Baker Street, London NW1 6XE",
    ),
    # India positive cases
    EvaluationCase(
        case_id="india_01",
        text="Home address: 18 Lake View Road, Chennai 600028",
        expected="18 Lake View Road, Chennai 600028",
    ),
    EvaluationCase(
        case_id="india_02",
        text="Permanent address: 24 Gandhi Nagar, Bengaluru 560001",
        expected="24 Gandhi Nagar, Bengaluru 560001",
    ),
    EvaluationCase(
        case_id="india_03",
        text="Postal address: 7 MG Road, Pune 411001",
        expected="7 MG Road, Pune 411001",
    ),
    EvaluationCase(
        case_id="india_04",
        text="Current address: 5 Park Avenue, Mumbai 400001",
        expected="5 Park Avenue, Mumbai 400001",
    ),
    # Field-boundary behaviour
    EvaluationCase(
        case_id="boundary_01",
        text=("Current address: 14 Queen Street, London SW1A 1AA Email: person@example.com"),
        expected="14 Queen Street, London SW1A 1AA",
    ),
    # Negative / ambiguity cases
    EvaluationCase(
        case_id="negative_01",
        text="Account number: 458721960341",
        expected=None,
    ),
    EvaluationCase(
        case_id="negative_02",
        text="Residence city: Chennai",
        expected=None,
    ),
    EvaluationCase(
        case_id="negative_03",
        text="Address verification completed successfully",
        expected=None,
    ),
    EvaluationCase(
        case_id="negative_04",
        text="Email address: alex.morgan@example.com",
        expected=None,
    ),
    EvaluationCase(
        case_id="negative_05",
        text="IP address: 192.168.1.1",
        expected=None,
    ),
    EvaluationCase(
        case_id="negative_06",
        text="Address: Chennai 600028",
        expected=None,
    ),
)


def _metric_values(
    true_positive: int,
    false_positive: int,
    false_negative: int,
) -> dict[str, float | int]:
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def main() -> None:
    detector = get_contextual_address_detector()

    true_positive = 0
    false_positive = 0
    false_negative = 0

    case_results: list[dict[str, object]] = []
    negative_predictions: list[dict[str, str]] = []

    started = perf_counter()

    for page_number, case in enumerate(_CASES, start=1):
        page = _SyntheticPage(
            page_number=page_number,
            text=case.text,
        )

        detections = detector.detect(cast(PageTextIndex, page))

        predicted = [item.text for item in detections]

        if case.expected is None:
            if predicted:
                false_positive += len(predicted)

                for value in predicted:
                    negative_predictions.append(
                        {
                            "case_id": case.case_id,
                            "text": value,
                        }
                    )
        else:
            if case.expected in predicted:
                true_positive += 1
            else:
                false_negative += 1

                # Any non-matching prediction is also an FP.
                false_positive += len(predicted)

        case_results.append(
            {
                "case_id": case.case_id,
                "input": case.text,
                "expected": case.expected,
                "predicted": predicted,
            }
        )

    elapsed_ms = round((perf_counter() - started) * 1000)

    positive_case_count = sum(case.expected is not None for case in _CASES)

    negative_case_count = len(_CASES) - positive_case_count

    result = {
        "dataset": ("synthetic_internal_contextual_address_evaluation_set"),
        "case_count": len(_CASES),
        "positive_case_count": positive_case_count,
        "negative_case_count": negative_case_count,
        "elapsed_ms": elapsed_ms,
        "average_ms_per_case": round(
            elapsed_ms / len(_CASES),
            3,
        ),
        "exact_match": _metric_values(
            true_positive,
            false_positive,
            false_negative,
        ),
        "negative_case_prediction_count": len(negative_predictions),
        "negative_case_predictions": (negative_predictions),
        "cases": case_results,
        "scope_note": (
            "Controlled synthetic engineering evaluation only; "
            "results are not representative of real-world "
            "postal-address detection performance."
        ),
    }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
