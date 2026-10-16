"""Held-out evaluation for the trained Mask-Vault contextual PII model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    load_dataset_jsonl,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.model import (
    ContextualPiiEncoderConfig,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.sequence_model import (
    ContextualPiiModel,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.tensor_data import (
    ContextualPiiTensorDataset,
    make_collate_fn,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.training import (
    evaluate_model,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    load_vocabulary,
)

DEFAULT_CORPUS_PATH = Path(
    "data/contextual_pii/processed/contextual_pii_v1.jsonl"
)

DEFAULT_VOCABULARY_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v1_vocab_freq1.json"
)

DEFAULT_CHECKPOINT_PATH = Path(
    "data/contextual_pii/processed/model_runs/"
    "contextual_pii_v1_cpu_seed42/best.pt"
)

DEFAULT_OUTPUT_PATH = Path(
    "data/contextual_pii/processed/model_runs/"
    "contextual_pii_v1_cpu_seed42/test_summary.json"
)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the frozen contextual PII model "
            "on the held-out test split."
        )
    )

    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
    )

    parser.add_argument(
        "--vocabulary",
        type=Path,
        default=DEFAULT_VOCABULARY_PATH,
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    return parser.parse_args()


def _load_model(
    *,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[
    ContextualPiiModel,
    dict[str, Any],
]:
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    raw_config = checkpoint.get(
        "encoder_config"
    )

    if not isinstance(
        raw_config,
        dict,
    ):
        raise RuntimeError(
            "Checkpoint does not contain a valid encoder_config."
        )

    config = ContextualPiiEncoderConfig.model_validate(
        raw_config
    )

    model = ContextualPiiModel(
        config
    )

    raw_state = checkpoint.get(
        "model_state_dict"
    )

    if not isinstance(
        raw_state,
        dict,
    ):
        raise RuntimeError(
            "Checkpoint does not contain model_state_dict."
        )

    model.load_state_dict(
        raw_state
    )

    model.to(
        device
    )

    model.eval()

    return (
        model,
        checkpoint,
    )


def main() -> None:
    args = _parse_arguments()

    if args.batch_size < 1:
        raise ValueError(
            "batch-size must be at least 1."
        )

    device = torch.device(
        "cpu"
    )

    records = load_dataset_jsonl(
        args.corpus
    )

    test_records = [
        record
        for record in records
        if record.split == "test"
    ]

    if not test_records:
        raise RuntimeError(
            "No test records were found."
        )

    vocabulary = load_vocabulary(
        args.vocabulary
    )

    dataset = ContextualPiiTensorDataset(
        test_records,
        vocabulary,
        max_characters_per_token=32,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(
            vocabulary
        ),
        num_workers=0,
    )

    model, checkpoint = _load_model(
        checkpoint_path=args.checkpoint,
        device=device,
    )

    metrics = evaluate_model(
        model=model,
        batches=loader,
        device=device,
    )

    result = {
        "evaluation_split": "test",
        "test_record_count": len(
            test_records
        ),
        "checkpoint_epoch": checkpoint[
            "epoch"
        ],
        "validation_macro_f1_at_selection": checkpoint[
            "validation_macro_f1"
        ],
        "test_loss": metrics.loss,
        "test_micro": {
            "precision": metrics.micro.precision,
            "recall": metrics.micro.recall,
            "f1": metrics.micro.f1,
        },
        "test_macro_f1": metrics.macro_f1,
        "per_entity": {
            entity_type: {
                "precision": entity_metrics.precision,
                "recall": entity_metrics.recall,
                "f1": entity_metrics.f1,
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
            for entity_type, entity_metrics
            in metrics.per_entity.items()
        },
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            result,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            result,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()