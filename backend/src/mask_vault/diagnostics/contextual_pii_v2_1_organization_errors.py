"""Detailed organization error analysis for contextual PII V2."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
    load_dataset_jsonl,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    id_to_label,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.tensor_data import (
    ContextualPiiTensorDataset,
    make_collate_fn,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.train_contextual_model import (
    _reload_checkpoint,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    load_vocabulary,
)

DOCUMENT_CORPUS_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_document_v2.jsonl"
)

VOCABULARY_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_1_vocab_freq1.json"
)

CHECKPOINT_PATH = Path(
    "data/contextual_pii/processed/"
    "model_runs/contextual_pii_v2_1_cpu_seed42/"
    "best.pt"
)

OUTPUT_PATH = Path(
    "data/contextual_pii/processed/"
    "model_runs/contextual_pii_v2_1_cpu_seed42/"
    "organization_error_analysis.json"
)

BATCH_SIZE = 64
MAX_EXAMPLES = 80


@dataclass(frozen=True)
class EntitySpan:
    """One token-index entity span."""

    entity_type: str
    start: int
    end: int


def _extract_spans(
    labels: list[ContextualPiiTag],
) -> list[EntitySpan]:
    spans: list[EntitySpan] = []

    current_type: str | None = None
    current_start: int | None = None

    def close_span(
        end: int,
    ) -> None:
        nonlocal current_type
        nonlocal current_start

        if (
            current_type is not None
            and current_start is not None
        ):
            spans.append(
                EntitySpan(
                    entity_type=current_type,
                    start=current_start,
                    end=end,
                )
            )

        current_type = None
        current_start = None

    for index, label in enumerate(
        labels
    ):
        value = label.value

        if value == "O":
            close_span(
                index
            )
            continue

        prefix, entity_type = value.split(
            "-",
            1,
        )

        if (
            prefix == "B"
            or current_type != entity_type
        ):
            close_span(
                index
            )
            current_type = entity_type
            current_start = index

    close_span(
        len(labels)
    )

    return spans


def _overlap(
    left: EntitySpan,
    right: EntitySpan,
) -> int:
    return max(
        0,
        min(
            left.end,
            right.end,
        )
        - max(
            left.start,
            right.start,
        ),
    )


def _span_text(
    tokens: list[str],
    span: EntitySpan,
) -> str:
    return " ".join(
        tokens[
            span.start : span.end
        ]
    )


def _entity_payload(
    tokens: list[str],
    span: EntitySpan,
) -> dict[str, Any]:
    return {
        "entity_type": span.entity_type,
        "start": span.start,
        "end": span.end,
        "text": _span_text(
            tokens,
            span,
        ),
    }


def _best_overlap(
    target: EntitySpan,
    candidates: list[EntitySpan],
) -> EntitySpan | None:
    overlapping = [
        candidate
        for candidate in candidates
        if _overlap(
            target,
            candidate,
        )
        > 0
    ]

    if not overlapping:
        return None

    return max(
        overlapping,
        key=lambda candidate: _overlap(
            target,
            candidate,
        ),
    )


def _gold_org_error_category(
    gold: EntitySpan,
    predictions: list[EntitySpan],
) -> tuple[str, EntitySpan | None]:
    best = _best_overlap(
        gold,
        predictions,
    )

    if best is None:
        return (
            "organization_completely_missed",
            None,
        )

    if best.entity_type != "ORGANIZATION":
        return (
            (
                "organization_predicted_as_"
                f"{best.entity_type.lower()}"
            ),
            best,
        )

    if (
        best.start >= gold.start
        and best.end <= gold.end
    ):
        return (
            "organization_boundary_too_short",
            best,
        )

    if (
        best.start <= gold.start
        and best.end >= gold.end
    ):
        return (
            "organization_boundary_too_long",
            best,
        )

    return (
        "organization_boundary_shifted",
        best,
    )


def _predicted_org_fp_category(
    predicted: EntitySpan,
    gold_spans: list[EntitySpan],
) -> tuple[str, EntitySpan | None]:
    best = _best_overlap(
        predicted,
        gold_spans,
    )

    if best is None:
        return (
            "spurious_organization",
            None,
        )

    if best.entity_type == "ORGANIZATION":
        return (
            "organization_boundary_false_positive",
            best,
        )

    return (
        (
            f"{best.entity_type.lower()}"
            "_predicted_as_organization"
        ),
        best,
    )


def _decode_validation(
    records: list[ContextualPiiSequence],
) -> dict[str, list[ContextualPiiTag]]:
    vocabulary = load_vocabulary(
        VOCABULARY_PATH
    )

    dataset = ContextualPiiTensorDataset(
        records,
        vocabulary,
        max_characters_per_token=32,
    )

    loader: DataLoader[Any] = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=make_collate_fn(
            vocabulary
        ),
    )

    device = torch.device(
        "cpu"
    )

    model = _reload_checkpoint(
        checkpoint_path=CHECKPOINT_PATH,
        device=device,
    )

    predictions: dict[
        str,
        list[ContextualPiiTag],
    ] = {}

    model.eval()

    with torch.no_grad():
        for batch in loader:
            word_ids = batch[
                "word_ids"
            ].to(
                device
            )

            character_ids = batch[
                "character_ids"
            ].to(
                device
            )

            lengths = batch[
                "lengths"
            ].to(
                device
            )

            mask = batch[
                "mask"
            ].to(
                device
            )

            paths = model.decode(
                word_ids=word_ids,
                character_ids=character_ids,
                lengths=lengths,
                mask=mask,
            )

            record_ids = batch[
                "record_ids"
            ]

            lengths_cpu = (
                lengths.detach().cpu()
            )

            for index, path in enumerate(
                paths
            ):
                sequence_length = int(
                    lengths_cpu[
                        index
                    ].item()
                )

                record_id = str(
                    record_ids[
                        index
                    ]
                )

                predictions[
                    record_id
                ] = [
                    id_to_label(
                        int(
                            label_id
                        )
                    )
                    for label_id in path[
                        :sequence_length
                    ]
                ]

    return predictions


def main() -> None:
    for path in (
        DOCUMENT_CORPUS_PATH,
        VOCABULARY_PATH,
        CHECKPOINT_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact not found: {path}"
            )

    records = [
        record
        for record in load_dataset_jsonl(
            DOCUMENT_CORPUS_PATH
        )
        if record.split == "validation"
    ]

    if len(
        records
    ) != 198:
        raise RuntimeError(
            "Unexpected document validation "
            f"count: {len(records)}"
        )

    predictions = _decode_validation(
        records
    )

    gold_error_counts: Counter[str] = (
        Counter()
    )

    false_positive_counts: Counter[str] = (
        Counter()
    )

    examples: list[
        dict[str, Any]
    ] = []

    gold_org_total = 0
    predicted_org_total = 0
    exact_true_positive = 0

    for record in records:
        predicted_labels = predictions[
            record.record_id
        ]

        gold_spans = _extract_spans(
            record.labels
        )

        predicted_spans = _extract_spans(
            predicted_labels
        )

        gold_orgs = [
            span
            for span in gold_spans
            if span.entity_type
            == "ORGANIZATION"
        ]

        predicted_orgs = [
            span
            for span in predicted_spans
            if span.entity_type
            == "ORGANIZATION"
        ]

        gold_org_total += len(
            gold_orgs
        )

        predicted_org_total += len(
            predicted_orgs
        )

        exact_gold_keys = {
            (
                span.start,
                span.end,
            )
            for span in gold_orgs
        }

        exact_prediction_keys = {
            (
                span.start,
                span.end,
            )
            for span in predicted_orgs
        }

        exact_matches = (
            exact_gold_keys
            & exact_prediction_keys
        )

        exact_true_positive += len(
            exact_matches
        )

        record_text = " ".join(
            record.tokens
        )

        for gold in gold_orgs:
            key = (
                gold.start,
                gold.end,
            )

            if key in exact_matches:
                continue

            (
                category,
                best_prediction,
            ) = _gold_org_error_category(
                gold,
                predicted_spans,
            )

            gold_error_counts[
                category
            ] += 1

            if len(
                examples
            ) < MAX_EXAMPLES:
                examples.append(
                    {
                        "direction": (
                            "gold_organization_error"
                        ),
                        "category": category,
                        "record_id": (
                            record.record_id
                        ),
                        "text": record_text,
                        "gold_organization": (
                            _entity_payload(
                                record.tokens,
                                gold,
                            )
                        ),
                        "best_overlapping_prediction": (
                            _entity_payload(
                                record.tokens,
                                best_prediction,
                            )
                            if best_prediction
                            is not None
                            else None
                        ),
                        "all_predicted_entities": [
                            _entity_payload(
                                record.tokens,
                                span,
                            )
                            for span
                            in predicted_spans
                        ],
                    }
                )

        for predicted in predicted_orgs:
            key = (
                predicted.start,
                predicted.end,
            )

            if key in exact_matches:
                continue

            (
                category,
                best_gold,
            ) = (
                _predicted_org_fp_category(
                    predicted,
                    gold_spans,
                )
            )

            false_positive_counts[
                category
            ] += 1

            if len(
                examples
            ) < MAX_EXAMPLES:
                examples.append(
                    {
                        "direction": (
                            "predicted_organization_false_positive"
                        ),
                        "category": category,
                        "record_id": (
                            record.record_id
                        ),
                        "text": record_text,
                        "predicted_organization": (
                            _entity_payload(
                                record.tokens,
                                predicted,
                            )
                        ),
                        "best_overlapping_gold": (
                            _entity_payload(
                                record.tokens,
                                best_gold,
                            )
                            if best_gold
                            is not None
                            else None
                        ),
                        "all_gold_entities": [
                            _entity_payload(
                                record.tokens,
                                span,
                            )
                            for span
                            in gold_spans
                        ],
                    }
                )

    false_negative = (
        gold_org_total
        - exact_true_positive
    )

    false_positive = (
        predicted_org_total
        - exact_true_positive
    )

    precision = (
        exact_true_positive
        / predicted_org_total
        if predicted_org_total
        else 0.0
    )

    recall = (
        exact_true_positive
        / gold_org_total
        if gold_org_total
        else 0.0
    )

    f1 = (
        2.0
        * precision
        * recall
        / (
            precision
            + recall
        )
        if (
            precision
            + recall
        )
        else 0.0
    )

    summary = {
        "checkpoint": str(
            CHECKPOINT_PATH
        ),
        "validation_record_count": len(
            records
        ),
        "test_data_used": False,
        "organization_exact_metrics": {
            "true_positive": (
                exact_true_positive
            ),
            "false_positive": (
                false_positive
            ),
            "false_negative": (
                false_negative
            ),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "gold_organization_error_counts": dict(
            sorted(
                gold_error_counts.items()
            )
        ),
        "predicted_organization_false_positive_counts": dict(
            sorted(
                false_positive_counts.items()
            )
        ),
        "examples": examples,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "organization_exact_metrics": (
                    summary[
                        "organization_exact_metrics"
                    ]
                ),
                "gold_organization_error_counts": (
                    summary[
                        "gold_organization_error_counts"
                    ]
                ),
                "predicted_organization_false_positive_counts": (
                    summary[
                        "predicted_organization_false_positive_counts"
                    ]
                ),
                "output": str(
                    OUTPUT_PATH
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()