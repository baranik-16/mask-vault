"""Validation-domain breakdown for the contextual PII V2 model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
    VocabularyArtifact,
    load_vocabulary,
)

MIXTURE_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_1_mixture.jsonl"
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
    "validation_breakdown.json"
)

DOCUMENT_SOURCE = (
    "mask_vault_document_synthetic_v2"
)

BATCH_SIZE = 64


def _loader(
    records: list[ContextualPiiSequence],
    vocabulary: VocabularyArtifact,
) -> DataLoader[Any]:
    dataset = ContextualPiiTensorDataset(
        records,
        vocabulary,
        max_characters_per_token=32,
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=make_collate_fn(
            vocabulary
        ),
    )


def _metrics_to_dict(
    metrics: EvaluationMetrics,
) -> dict[str, Any]:
    per_entity: dict[str, Any] = {}

    for entity_name, entity_metrics in (
        metrics.per_entity.items()
    ):
        key = (
            entity_name.value
            if hasattr(
                entity_name,
                "value",
            )
            else str(
                entity_name
            )
        )

        per_entity[key] = {
            "precision": (
                entity_metrics.precision
            ),
            "recall": (
                entity_metrics.recall
            ),
            "f1": (
                entity_metrics.f1
            ),
            "true_positive": (
                entity_metrics.true_positive
            ),
            "false_positive": (
                entity_metrics.false_positive
            ),
            "false_negative": (
                entity_metrics.false_negative
            ),
        }

    return {
        "loss": metrics.loss,
        "micro": {
            "precision": (
                metrics.micro.precision
            ),
            "recall": (
                metrics.micro.recall
            ),
            "f1": metrics.micro.f1,
        },
        "macro_f1": (
            metrics.macro_f1
        ),
        "gap_to_80_percent": max(
            0.0,
            0.80 - metrics.macro_f1,
        ),
        "per_entity": per_entity,
    }


def main() -> None:
    for path in (
        MIXTURE_PATH,
        DOCUMENT_CORPUS_PATH,
        VOCABULARY_PATH,
        CHECKPOINT_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact not found: {path}"
            )

    device = torch.device(
        "cpu"
    )

    vocabulary = load_vocabulary(
        VOCABULARY_PATH
    )

    model = _reload_checkpoint(
        checkpoint_path=CHECKPOINT_PATH,
        device=device,
    )

    mixture_records = load_dataset_jsonl(
        MIXTURE_PATH
    )

    document_records = load_dataset_jsonl(
        DOCUMENT_CORPUS_PATH
    )

    combined_validation = [
        record
        for record in mixture_records
        if record.split == "validation"
    ]

    general_validation = [
        record
        for record in combined_validation
        if record.source_dataset
        != DOCUMENT_SOURCE
    ]

    document_validation = [
        record
        for record in document_records
        if record.split == "validation"
    ]

    if len(
        combined_validation
    ) != 3094:
        raise RuntimeError(
            "Unexpected combined validation count: "
            f"{len(combined_validation)}"
        )

    if len(
        general_validation
    ) != 2500:
        raise RuntimeError(
            "Unexpected general validation count: "
            f"{len(general_validation)}"
        )

    if len(
        document_validation
    ) != 198:
        raise RuntimeError(
            "Unexpected document validation count: "
            f"{len(document_validation)}"
        )

    combined_metrics = evaluate_model(
        model=model,
        batches=_loader(
            combined_validation,
            vocabulary,
        ),
        device=device,
    )

    general_metrics = evaluate_model(
        model=model,
        batches=_loader(
            general_validation,
            vocabulary,
        ),
        device=device,
    )

    document_metrics = evaluate_model(
        model=model,
        batches=_loader(
            document_validation,
            vocabulary,
        ),
        device=device,
    )

    summary = {
        "checkpoint": str(
            CHECKPOINT_PATH
        ),
        "checkpoint_epoch": 11,
        "test_data_used": False,
        "combined_weighted_validation": {
            "record_count": len(
                combined_validation
            ),
            **_metrics_to_dict(
                combined_metrics
            ),
        },
        "general_validation_selected": {
            "record_count": len(
                general_validation
            ),
            **_metrics_to_dict(
                general_metrics
            ),
        },
        "document_validation_unique": {
            "record_count": len(
                document_validation
            ),
            **_metrics_to_dict(
                document_metrics
            ),
        },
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
            summary,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()