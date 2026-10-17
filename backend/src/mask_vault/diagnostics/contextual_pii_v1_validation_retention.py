"""Full V1 validation retention evaluation for contextual PII checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import torch
from torch.utils.data import DataLoader

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    load_dataset_jsonl,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.tensor_data import (
    ContextualPiiTensorDataset,
    make_collate_fn,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.train_contextual_model import (
    _reload_checkpoint,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.training import (
    EvaluationMetrics,
    evaluate_model,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    load_vocabulary,
)

V1_CORPUS = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v1.jsonl"
)

EXPECTED_VALIDATION_RECORDS = 9813

BATCH_SIZE = 64

MODEL_PATHS = {
    "v1": {
        "checkpoint": Path(
            "data/contextual_pii/processed/model_runs/"
            "contextual_pii_v1_cpu_seed42/best.pt"
        ),
        "vocabulary": Path(
            "data/contextual_pii/processed/"
            "contextual_pii_v1_vocab_freq1.json"
        ),
    },
    "v2_1": {
        "checkpoint": Path(
            "data/contextual_pii/processed/model_runs/"
            "contextual_pii_v2_1_cpu_seed42/best.pt"
        ),
        "vocabulary": Path(
            "data/contextual_pii/processed/"
            "contextual_pii_v2_1_vocab_freq1.json"
        ),
    },
    "v2_2": {
        "checkpoint": Path(
            "data/contextual_pii/processed/model_runs/"
            "contextual_pii_v2_2_cpu_seed42/best.pt"
        ),
        "vocabulary": Path(
            "data/contextual_pii/processed/"
            "contextual_pii_v2_2_vocab_freq1.json"
        ),
    },
}



class _MetricValues(Protocol):
    @property
    def precision(self) -> float: ...

    @property
    def recall(self) -> float: ...

    @property
    def f1(self) -> float: ...

    @property
    def true_positive(self) -> int: ...

    @property
    def false_positive(self) -> int: ...

    @property
    def false_negative(self) -> int: ...


def _metric_payload(
    metrics: _MetricValues,
) -> dict[str, float | int]:
    return {
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "true_positive": (
            metrics.true_positive
        ),
        "false_positive": (
            metrics.false_positive
        ),
        "false_negative": (
            metrics.false_negative
        ),
    }


def _evaluation_payload(
    metrics: EvaluationMetrics,
) -> dict[str, object]:
    per_entity: dict[
        str,
        dict[str, float | int],
    ] = {}

    for entity_type, values in (
        metrics.per_entity.items()
    ):
        name = getattr(
            entity_type,
            "value",
            str(entity_type),
        )

        per_entity[
            str(name)
        ] = _metric_payload(
            values
        )

    return {
        "loss": metrics.loss,
        "micro": _metric_payload(
            metrics.micro
        ),
        "macro_f1": (
            metrics.macro_f1
        ),
        "per_entity": per_entity,
    }


def _evaluate_checkpoint(
    *,
    records: list[ContextualPiiSequence],
    checkpoint_path: Path,
    vocabulary_path: Path,
    device: torch.device,
) -> dict[str, object]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            checkpoint_path
        )

    if not vocabulary_path.is_file():
        raise FileNotFoundError(
            vocabulary_path
        )

    vocabulary = load_vocabulary(
        vocabulary_path
    )

    dataset = ContextualPiiTensorDataset(
        records,
        vocabulary,
        max_characters_per_token=32,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=make_collate_fn(
            vocabulary
        ),
    )

    model = _reload_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    metrics = evaluate_model(
        model=model,
        batches=loader,
        device=device,
    )

    return {
        "checkpoint": str(
            checkpoint_path
        ),
        "vocabulary": str(
            vocabulary_path
        ),
        "record_count": len(
            records
        ),
        **_evaluation_payload(
            metrics
        ),
    }


def main() -> None:
    records = load_dataset_jsonl(
        V1_CORPUS
    )

    validation_records = [
        record
        for record in records
        if record.split
        == "validation"
    ]

    if len(
        validation_records
    ) != EXPECTED_VALIDATION_RECORDS:
        raise RuntimeError(
            "Unexpected V1 validation "
            "record count: "
            f"{len(validation_records)}"
        )

    if any(
        record.split != "validation"
        for record in validation_records
    ):
        raise RuntimeError(
            "Non-validation records entered "
            "retention evaluation."
        )

    device = torch.device(
        "cpu"
    )

    results: dict[
        str,
        object,
    ] = {}

    for model_name, paths in (
        MODEL_PATHS.items()
    ):
        print(
            "Evaluating "
            f"{model_name} on "
            f"{len(validation_records)} "
            "canonical V1 validation records..."
        )

        results[
            model_name
        ] = _evaluate_checkpoint(
            records=validation_records,
            checkpoint_path=paths[
                "checkpoint"
            ],
            vocabulary_path=paths[
                "vocabulary"
            ],
            device=device,
        )

    output = {
        "dataset": (
            "contextual_pii_v1"
        ),
        "split": "validation",
        "record_count": len(
            validation_records
        ),
        "evaluation_layer": (
            "native_sequence_model"
        ),
        "batch_size": BATCH_SIZE,
        "test_data_used": False,
        "models": results,
        "scope_note": (
            "Exact entity-level evaluation using "
            "the canonical V1 validation token "
            "sequences and the same tensor/model "
            "evaluation path used during training. "
            "No test records are evaluated."
        ),
    }

    print(
        json.dumps(
            output,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()