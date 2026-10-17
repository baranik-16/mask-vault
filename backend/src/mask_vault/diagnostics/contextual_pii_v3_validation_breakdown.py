"""Native validation breakdown for the Mask-Vault contextual PII V3 model."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    load_dataset_jsonl,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.sequence_model import (
    ContextualPiiModel,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.tensor_data import (
    ContextualPiiTensorDataset,
    make_collate_fn,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.train_contextual_model import (
    _reload_checkpoint,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.training import (
    EntityMetrics,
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

V3_DEV_CORPUS = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_document_v3_dev.jsonl"
)

CHECKPOINT_PATH = Path(
    "data/contextual_pii/processed/model_runs/"
    "contextual_pii_v3_cpu_seed42/best.pt"
)

VOCABULARY_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v3_vocab_freq1.json"
)

BATCH_SIZE = 64

EXPECTED_V1_VALIDATION_RECORDS = 9813
EXPECTED_V3_VALIDATION_RECORDS = 550


def _metric_payload(
    metrics: EntityMetrics,
) -> dict[str, float | int]:
    return {
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "true_positive": metrics.true_positive,
        "false_positive": metrics.false_positive,
        "false_negative": metrics.false_negative,
    }


def _evaluation_payload(
    metrics: EvaluationMetrics,
) -> dict[str, object]:
    return {
        "loss": metrics.loss,
        "micro": _metric_payload(
            metrics.micro
        ),
        "macro_f1": metrics.macro_f1,
        "per_entity": {
            entity_type: _metric_payload(
                values
            )
            for entity_type, values
            in metrics.per_entity.items()
        },
    }


def _validation_records(
    records: list[ContextualPiiSequence],
) -> list[ContextualPiiSequence]:
    return [
        record
        for record in records
        if record.split == "validation"
    ]


def _evaluate(
    records: list[ContextualPiiSequence],
    *,
    model: ContextualPiiModel,
    vocabulary_path: Path,
    device: torch.device,
) -> EvaluationMetrics:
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

    return evaluate_model(
        model=model,
        batches=loader,
        device=device,
    )


def main() -> None:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            CHECKPOINT_PATH
        )

    if not VOCABULARY_PATH.is_file():
        raise FileNotFoundError(
            VOCABULARY_PATH
        )

    v1_records = load_dataset_jsonl(
        V1_CORPUS
    )

    v3_dev_records = load_dataset_jsonl(
        V3_DEV_CORPUS
    )

    if any(
        record.split == "test"
        for record in v3_dev_records
    ):
        raise RuntimeError(
            "V3 development corpus unexpectedly "
            "contains test records."
        )

    v1_validation = _validation_records(
        v1_records
    )

    v3_validation = _validation_records(
        v3_dev_records
    )

    if len(
        v1_validation
    ) != EXPECTED_V1_VALIDATION_RECORDS:
        raise RuntimeError(
            "Unexpected V1 validation count: "
            f"{len(v1_validation)}"
        )

    if len(
        v3_validation
    ) != EXPECTED_V3_VALIDATION_RECORDS:
        raise RuntimeError(
            "Unexpected V3 validation count: "
            f"{len(v3_validation)}"
        )

    device = torch.device(
        "cpu"
    )

    model = _reload_checkpoint(
        checkpoint_path=CHECKPOINT_PATH,
        device=device,
    )

    print(
        "Evaluating V3 on full V1 validation..."
    )

    v1_metrics = _evaluate(
        v1_validation,
        model=model,
        vocabulary_path=VOCABULARY_PATH,
        device=device,
    )

    print(
        "Evaluating V3 on V3 document validation..."
    )

    v3_metrics = _evaluate(
        v3_validation,
        model=model,
        vocabulary_path=VOCABULARY_PATH,
        device=device,
    )

    output = {
        "model": "contextual_pii_v3_cpu_seed42",
        "checkpoint": str(
            CHECKPOINT_PATH
        ),
        "vocabulary": str(
            VOCABULARY_PATH
        ),
        "test_data_used": False,
        "v3_test_file_loaded": False,
        "v1_validation": {
            "record_count": len(
                v1_validation
            ),
            **_evaluation_payload(
                v1_metrics
            ),
        },
        "v3_document_validation": {
            "record_count": len(
                v3_validation
            ),
            **_evaluation_payload(
                v3_metrics
            ),
        },
        "scope_note": (
            "Native sequence-model evaluation only. "
            "The sealed V3 test corpus is not loaded "
            "or evaluated."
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