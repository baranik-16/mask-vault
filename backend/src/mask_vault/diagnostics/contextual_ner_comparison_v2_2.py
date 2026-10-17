"""Side-by-side evaluation of spaCy and Mask-Vault contextual NER."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Protocol, cast

from mask_vault.diagnostics.contextual_ner_evaluation import (
    _CASES,
    _boundary_aware_metrics,
    _exact_metrics,
    _per_type_metrics,
    _SyntheticPage,
)
from mask_vault.modules.document_intelligence.pii.custom_contextual_model import (
    CustomContextualPiiDetector,
)
from mask_vault.modules.document_intelligence.pii.dependencies import (
    get_contextual_ner_detector,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import DetectionCandidate

CHECKPOINT_PATH = Path(
    "data/contextual_pii/processed/model_runs/"
    "contextual_pii_v2_2_cpu_seed42/best.pt"
)

VOCABULARY_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_2_vocab_freq1.json"
)


class _Detector(Protocol):
    def detect(
        self,
        page: PageTextIndex,
    ) -> list[DetectionCandidate]:
        ...


def _evaluate(
    detector: _Detector,
) -> dict[str, object]:
    expected: set[
        tuple[str, str, str]
    ] = set()

    predicted: set[
        tuple[str, str, str]
    ] = set()

    case_results: list[
        dict[str, object]
    ] = []

    started = perf_counter()

    for page_number, case in enumerate(
        _CASES,
        start=1,
    ):
        page = _SyntheticPage(
            page_number=page_number,
            text=case.text,
        )

        detections = detector.detect(
            cast(
                PageTextIndex,
                page,
            )
        )

        case_expected = {
            (
                entity_type,
                text,
            )
            for entity_type, text
            in case.expected
        }

        case_predicted = {
            (
                item.entity_type.value,
                item.text,
            )
            for item in detections
        }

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
                    for entity_type, text
                    in sorted(
                        case_expected
                    )
                ],
                "predicted": [
                    {
                        "entity_type": entity_type,
                        "text": text,
                    }
                    for entity_type, text
                    in sorted(
                        case_predicted
                    )
                ],
            }
        )

    elapsed_ms = (
        perf_counter()
        - started
    ) * 1000

    negative_case_ids = {
        case.case_id
        for case in _CASES
        if not case.expected
    }

    negative_predictions = [
        {
            "case_id": case_id,
            "entity_type": entity_type,
            "text": text,
        }
        for case_id, entity_type, text
        in sorted(
            predicted
        )
        if case_id
        in negative_case_ids
    ]

    return {
        "predicted_entity_count": len(
            predicted
        ),
        "elapsed_ms": round(
            elapsed_ms,
            3,
        ),
        "average_ms_per_case": round(
            elapsed_ms
            / len(
                _CASES
            ),
            3,
        ),
        "exact_match": _exact_metrics(
            expected,
            predicted,
        ),
        "boundary_aware": (
            _boundary_aware_metrics(
                expected,
                predicted,
            )
        ),
        "per_entity_type_exact": (
            _per_type_metrics(
                expected,
                predicted,
            )
        ),
        "negative_case_prediction_count": len(
            negative_predictions
        ),
        "negative_case_predictions": (
            negative_predictions
        ),
        "cases": case_results,
    }


def main() -> None:
    spacy_detector = (
        get_contextual_ner_detector()
    )

    custom_detector = (
        CustomContextualPiiDetector(
            checkpoint_path=CHECKPOINT_PATH,
            vocabulary_path=VOCABULARY_PATH,
            evidence_score=0.75,
        )
    )

    warmup_page = _SyntheticPage(
        page_number=999,
        text=(
            "Account holder Alex Morgan "
            "in London"
        ),
    )

    custom_cold_started = (
        perf_counter()
    )

    custom_detector.detect(
        cast(
            PageTextIndex,
            warmup_page,
        )
    )

    custom_cold_ms = (
        perf_counter()
        - custom_cold_started
    ) * 1000

    spacy_detector.detect(
        cast(
            PageTextIndex,
            warmup_page,
        )
    )

    result = {
        "dataset": (
            "synthetic_internal_"
            "contextual_ner_evaluation_set"
        ),
        "case_count": len(
            _CASES
        ),
        "checkpoint_exists": (
            CHECKPOINT_PATH.is_file()
        ),
        "vocabulary_exists": (
            VOCABULARY_PATH.is_file()
        ),
        "custom_model_cold_start_ms": round(
            custom_cold_ms,
            3,
        ),
        "spacy": _evaluate(
            spacy_detector
        ),
        "custom_v2_2": _evaluate(
            custom_detector
        ),
        "scope_note": (
            "Controlled synthetic document-style "
            "engineering evaluation only; results "
            "are not representative of real-world "
            "PII performance."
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