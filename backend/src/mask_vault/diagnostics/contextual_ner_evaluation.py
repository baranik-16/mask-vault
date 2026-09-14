"""Expanded controlled evaluation for local contextual NER."""

from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter
from typing import cast

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.pii.dependencies import (
    get_contextual_ner_detector,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """One controlled contextual-NER example."""

    case_id: str
    text: str
    expected: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class _SyntheticPage:
    """Minimal page contract used to isolate NER semantic behaviour."""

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
            y0=0.1,
            x1=0.9,
            y1=0.2,
        )


_CASES = (
    # PERSON_NAME
    EvaluationCase(
        case_id="person_01",
        text="Account holder Priya Raman",
        expected=(("person_name", "Priya Raman"),),
    ),
    EvaluationCase(
        case_id="person_02",
        text="This payslip belongs to James O'Connor",
        expected=(("person_name", "James O'Connor"),),
    ),
    EvaluationCase(
        case_id="person_03",
        text="Certificate awarded to Sarah Williams",
        expected=(("person_name", "Sarah Williams"),),
    ),
    EvaluationCase(
        case_id="person_04",
        text="Employee name Daniel Chen",
        expected=(("person_name", "Daniel Chen"),),
    ),
    EvaluationCase(
        case_id="person_05",
        text="Applicant Meera Krishnan",
        expected=(("person_name", "Meera Krishnan"),),
    ),
    # ORGANIZATION
    EvaluationCase(
        case_id="org_01",
        text="Employer Barclays Bank PLC",
        expected=(("organization", "Barclays Bank PLC"),),
    ),
    EvaluationCase(
        case_id="org_02",
        text="Issued by University of Warwick",
        expected=(("organization", "University of Warwick"),),
    ),
    EvaluationCase(
        case_id="org_03",
        text="Employer Acme Solutions Ltd",
        expected=(("organization", "Acme Solutions Ltd"),),
    ),
    EvaluationCase(
        case_id="org_04",
        text="Employment verified by Infosys Limited",
        expected=(("organization", "Infosys Limited"),),
    ),
    EvaluationCase(
        case_id="org_05",
        text="Account maintained by Northbridge Bank",
        expected=(("organization", "Northbridge Bank"),),
    ),
    # LOCATION
    EvaluationCase(
        case_id="location_01",
        text="Residence city Chennai",
        expected=(("location", "Chennai"),),
    ),
    EvaluationCase(
        case_id="location_02",
        text="Branch office Birmingham",
        expected=(("location", "Birmingham"),),
    ),
    EvaluationCase(
        case_id="location_03",
        text="Place of issue London",
        expected=(("location", "London"),),
    ),
    EvaluationCase(
        case_id="location_04",
        text="Country United Kingdom",
        expected=(("location", "United Kingdom"),),
    ),
    EvaluationCase(
        case_id="location_05",
        text="Campus located in Coventry",
        expected=(("location", "Coventry"),),
    ),
    # NEGATIVE / AMBIGUOUS CASES
    EvaluationCase(
        case_id="negative_01",
        text="Payment is due in May",
        expected=(),
    ),
    EvaluationCase(
        case_id="negative_02",
        text="Reading level was recorded as 42",
        expected=(),
    ),
    EvaluationCase(
        case_id="negative_03",
        text="Please visit the nearest bank branch",
        expected=(),
    ),
    EvaluationCase(
        case_id="negative_04",
        text="Apple was placed on the desk",
        expected=(),
    ),
    EvaluationCase(
        case_id="negative_05",
        text="Branch code is shown above",
        expected=(),
    ),
)

_ENTITY_TYPES = (
    "person_name",
    "organization",
    "location",
)

_BOUNDARY_THRESHOLD = 0.80


def _normalize_tokens(value: str) -> set[str]:
    return {
        token.strip(".,:;()[]{}'\"").lower()
        for token in value.split()
        if token.strip(".,:;()[]{}'\"")
    }


def _boundary_similarity(first: str, second: str) -> float:
    first_tokens = _normalize_tokens(first)
    second_tokens = _normalize_tokens(second)

    if not first_tokens or not second_tokens:
        return 0.0

    intersection = len(first_tokens & second_tokens)

    return (2 * intersection) / (len(first_tokens) + len(second_tokens))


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


def _exact_metrics(
    expected: set[tuple[str, str, str]],
    predicted: set[tuple[str, str, str]],
) -> dict[str, float | int]:
    return _metric_values(
        true_positive=len(expected & predicted),
        false_positive=len(predicted - expected),
        false_negative=len(expected - predicted),
    )


def _boundary_aware_metrics(
    expected: set[tuple[str, str, str]],
    predicted: set[tuple[str, str, str]],
) -> dict[str, float | int]:
    matched_expected: set[tuple[str, str, str]] = set()
    matched_predicted: set[tuple[str, str, str]] = set()

    for expected_item in sorted(expected):
        expected_case, expected_type, expected_text = expected_item

        possible_matches = [
            predicted_item
            for predicted_item in predicted
            if predicted_item not in matched_predicted
            and predicted_item[0] == expected_case
            and predicted_item[1] == expected_type
        ]

        best_match: tuple[str, str, str] | None = None
        best_similarity = 0.0

        for predicted_item in possible_matches:
            similarity = _boundary_similarity(
                expected_text,
                predicted_item[2],
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_match = predicted_item

        if best_match is not None and best_similarity >= _BOUNDARY_THRESHOLD:
            matched_expected.add(expected_item)
            matched_predicted.add(best_match)

    metrics = _metric_values(
        true_positive=len(matched_expected),
        false_positive=len(predicted - matched_predicted),
        false_negative=len(expected - matched_expected),
    )

    return {
        "threshold": _BOUNDARY_THRESHOLD,
        **metrics,
    }


def _per_type_metrics(
    expected: set[tuple[str, str, str]],
    predicted: set[tuple[str, str, str]],
) -> dict[str, dict[str, float | int]]:
    output: dict[str, dict[str, float | int]] = {}

    for entity_type in _ENTITY_TYPES:
        expected_subset = {item for item in expected if item[1] == entity_type}
        predicted_subset = {item for item in predicted if item[1] == entity_type}

        output[entity_type] = _exact_metrics(
            expected_subset,
            predicted_subset,
        )

    return output


def main() -> None:
    detector = get_contextual_ner_detector()

    expected: set[tuple[str, str, str]] = set()
    predicted: set[tuple[str, str, str]] = set()

    case_results: list[dict[str, object]] = []

    started = perf_counter()

    for page_number, case in enumerate(_CASES, start=1):
        page = _SyntheticPage(
            page_number=page_number,
            text=case.text,
        )

        detections = detector.detect(cast(PageTextIndex, page))

        case_expected = {(entity_type, text) for entity_type, text in case.expected}

        case_predicted = {(item.entity_type.value, item.text) for item in detections}

        for entity_type, text in case_expected:
            expected.add(
                (
                    case.case_id,
                    entity_type,
                    text,
                )
            )

        for entity_type, text in case_predicted:
            predicted.add(
                (
                    case.case_id,
                    entity_type,
                    text,
                )
            )

        case_results.append(
            {
                "case_id": case.case_id,
                "text": case.text,
                "expected": [
                    {
                        "entity_type": entity_type,
                        "text": text,
                    }
                    for entity_type, text in sorted(case_expected)
                ],
                "predicted": [
                    {
                        "entity_type": entity_type,
                        "text": text,
                    }
                    for entity_type, text in sorted(case_predicted)
                ],
            }
        )

    elapsed_ms = round((perf_counter() - started) * 1000)

    exact = _exact_metrics(expected, predicted)

    boundary_aware = _boundary_aware_metrics(
        expected,
        predicted,
    )

    false_positives = predicted - expected
    false_negatives = expected - predicted

    negative_case_ids = {case.case_id for case in _CASES if not case.expected}

    negative_case_predictions = [
        {
            "case_id": case_id,
            "entity_type": entity_type,
            "text": text,
        }
        for case_id, entity_type, text in sorted(predicted)
        if case_id in negative_case_ids
    ]

    result = {
        "dataset": ("synthetic_internal_contextual_ner_evaluation_set"),
        "case_count": len(_CASES),
        "expected_entity_count": len(expected),
        "predicted_entity_count": len(predicted),
        "elapsed_ms": elapsed_ms,
        "average_ms_per_case": round(
            elapsed_ms / len(_CASES),
            3,
        ),
        "exact_match": exact,
        "boundary_aware": boundary_aware,
        "per_entity_type_exact": _per_type_metrics(
            expected,
            predicted,
        ),
        "negative_case_count": len(negative_case_ids),
        "negative_case_prediction_count": len(negative_case_predictions),
        "negative_case_predictions": (negative_case_predictions),
        "false_positives": [
            {
                "case_id": case_id,
                "entity_type": entity_type,
                "text": text,
            }
            for case_id, entity_type, text in sorted(false_positives)
        ],
        "false_negatives": [
            {
                "case_id": case_id,
                "entity_type": entity_type,
                "text": text,
            }
            for case_id, entity_type, text in sorted(false_negatives)
        ],
        "cases": case_results,
        "scope_note": (
            "Controlled synthetic engineering evaluation only; "
            "results are not representative of real-world "
            "contextual NER performance."
        ),
    }

    print(
        json.dumps(
            result,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
