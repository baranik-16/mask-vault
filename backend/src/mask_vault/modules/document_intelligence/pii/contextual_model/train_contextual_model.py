"""Command-line training entry point for the Mask-Vault contextual PII model."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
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
    TrainingConfig,
    evaluate_model,
    train_model,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    PAD_CHARACTER,
    PAD_TOKEN,
    UNK_TOKEN,
    VocabularyArtifact,
    load_vocabulary,
)

DEFAULT_CORPUS_PATH = Path(
    "data/contextual_pii/processed/contextual_pii_v1.jsonl"
)

DEFAULT_VOCABULARY_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v1_vocab_freq1.json"
)

DEFAULT_OUTPUT_ROOT = Path(
    "data/contextual_pii/processed/model_runs"
)

SMOKE_TRAIN_RECORDS = 256
SMOKE_VALIDATION_RECORDS = 128


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train the Mask-Vault contextual PII "
            "BiLSTM + character CNN + CRF model."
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
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--maximum-epochs",
        type=int,
        default=None,
        help=(
            "Override the default maximum number "
            "of training epochs."
        ),
    )

    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help=(
            "Override the default early-stopping "
            "patience."
        ),
    )
    parser.add_argument(
        "--device",
        choices=(
            "auto",
            "cpu",
            "cuda",
        ),
        default="auto",
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Use small train/validation subsets "
            "for integration verification."
        ),
    )

    return parser.parse_args()


def _resolve_device(
    requested: str,
) -> torch.device:
    if requested == "cpu":
        return torch.device(
            "cpu"
        )

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        return torch.device(
            "cuda"
        )

    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def _sample_records(
    records: list[ContextualPiiSequence],
    *,
    maximum_records: int,
    seed: int,
) -> list[ContextualPiiSequence]:
    if len(records) <= maximum_records:
        return records

    generator = random.Random(
        seed
    )

    selected_indices = sorted(
        generator.sample(
            range(
                len(records)
            ),
            maximum_records,
        )
    )

    return [
        records[
            index
        ]
        for index in selected_indices
    ]


def _build_model(
    vocabulary: VocabularyArtifact,
) -> ContextualPiiModel:
    config = ContextualPiiEncoderConfig(
        token_vocabulary_size=len(
            vocabulary.token_to_id
        ),
        character_vocabulary_size=len(
            vocabulary.character_to_id
        ),
        token_padding_id=vocabulary.token_to_id[
            PAD_TOKEN
        ],
        token_unknown_id=vocabulary.token_to_id[
            UNK_TOKEN
        ],
        character_padding_id=vocabulary.character_to_id[
            PAD_CHARACTER
        ],
        word_embedding_dim=128,
        character_embedding_dim=32,
        character_channels=64,
        character_kernel_size=3,
        lstm_hidden_size=128,
        dropout=0.30,
        word_dropout=0.05,
    )

    return ContextualPiiModel(
        config
    )


def _reload_checkpoint(
    *,
    checkpoint_path: Path,
    device: torch.device,
) -> ContextualPiiModel:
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

    return model


def _write_run_summary(
    *,
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            payload,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = _parse_arguments()

    if args.batch_size < 1:
        raise ValueError(
            "batch-size must be at least 1."
        )

    corpus_path: Path = args.corpus
    vocabulary_path: Path = args.vocabulary

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus not found: {corpus_path}"
        )

    if not vocabulary_path.exists():
        raise FileNotFoundError(
            f"Vocabulary not found: {vocabulary_path}"
        )

    device = _resolve_device(
        args.device
    )

    records = load_dataset_jsonl(
        corpus_path
    )

    training_records = [
        record
        for record in records
        if record.split == "train"
    ]

    validation_records = [
        record
        for record in records
        if record.split == "validation"
    ]

    if not training_records:
        raise RuntimeError(
            "No training records were found."
        )

    if not validation_records:
        raise RuntimeError(
            "No validation records were found."
        )

    original_training_count = len(
        training_records
    )

    original_validation_count = len(
        validation_records
    )

    if args.smoke:
        training_records = _sample_records(
            training_records,
            maximum_records=SMOKE_TRAIN_RECORDS,
            seed=42,
        )

        validation_records = _sample_records(
            validation_records,
            maximum_records=SMOKE_VALIDATION_RECORDS,
            seed=43,
        )

    vocabulary = load_vocabulary(
        vocabulary_path
    )

    training_dataset = ContextualPiiTensorDataset(
        training_records,
        vocabulary,
        max_characters_per_token=32,
    )

    validation_dataset = ContextualPiiTensorDataset(
        validation_records,
        vocabulary,
        max_characters_per_token=32,
    )

    collate = make_collate_fn(
        vocabulary
    )

    data_generator = torch.Generator()
    data_generator.manual_seed(
        42
    )

    training_loader = DataLoader(
        training_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        generator=data_generator,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    model = _build_model(
        vocabulary
    )

    output_directory = (
        args.output
        if args.output is not None
        else (
            DEFAULT_OUTPUT_ROOT
            / (
                "smoke"
                if args.smoke
                else "contextual_pii_v1"
            )
        )
    )

    checkpoint_path = (
        output_directory
        / "best.pt"
    )

    history_path = (
        output_directory
        / "history.json"
    )

    default_maximum_epochs = (
        2
        if args.smoke
        else 20
    )

    default_early_stopping_patience = (
        2
        if args.smoke
        else 3
    )

    maximum_epochs = (
        args.maximum_epochs
        if args.maximum_epochs is not None
        else default_maximum_epochs
    )

    early_stopping_patience = (
        args.early_stopping_patience
        if args.early_stopping_patience is not None
        else default_early_stopping_patience
    )

    if maximum_epochs < 1:
        raise ValueError(
            "maximum-epochs must be at least 1."
        )

    if early_stopping_patience < 1:
        raise ValueError(
            "early-stopping-patience must be at least 1."
        )

    training_config = TrainingConfig(
        learning_rate=1e-3,
        weight_decay=0.01,
        maximum_epochs=maximum_epochs,
        early_stopping_patience=(
            early_stopping_patience
        ),
        maximum_gradient_norm=5.0,
        seed=42,
    )

    print(
        json.dumps(
            {
                "mode": (
                    "smoke"
                    if args.smoke
                    else "full"
                ),
                "device": str(
                    device
                ),
                "training_records": len(
                    training_records
                ),
                "validation_records": len(
                    validation_records
                ),
                "available_training_records": (
                    original_training_count
                ),
                "available_validation_records": (
                    original_validation_count
                ),
                "token_vocabulary_size": len(
                    vocabulary.token_to_id
                ),
                "character_vocabulary_size": len(
                    vocabulary.character_to_id
                ),
                "batch_size": args.batch_size,
                "output_directory": str(
                    output_directory
                ),
            },
            indent=2,
        )
    )

    result = train_model(
        model=model,
        training_batches=training_loader,
        validation_batches=validation_loader,
        device=device,
        checkpoint_path=checkpoint_path,
        history_path=history_path,
        config=training_config,
    )

    restored_model = _reload_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    restored_validation = evaluate_model(
        model=restored_model,
        batches=validation_loader,
        device=device,
    )

    summary = {
        "mode": (
            "smoke"
            if args.smoke
            else "full"
        ),
        "device": str(
            device
        ),
        "training_record_count": len(
            training_records
        ),
        "validation_record_count": len(
            validation_records
        ),
        "best_epoch": result.best_epoch,
        "epochs_completed": (
            result.epochs_completed
        ),
        "stopped_early": (
            result.stopped_early
        ),
        "best_validation_macro_f1": (
            result.best_validation_macro_f1
        ),
        "reloaded_validation_loss": (
            restored_validation.loss
        ),
        "reloaded_validation_micro": {
            "precision": (
                restored_validation.micro.precision
            ),
            "recall": (
                restored_validation.micro.recall
            ),
            "f1": (
                restored_validation.micro.f1
            ),
        },
        "reloaded_validation_macro_f1": (
            restored_validation.macro_f1
        ),
        "per_entity": {
            entity_type: {
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "true_positive": metrics.true_positive,
                "false_positive": metrics.false_positive,
                "false_negative": metrics.false_negative,
            }
            for entity_type, metrics
            in restored_validation.per_entity.items()
        },
        "checkpoint": str(
            checkpoint_path
        ),
    }

    _write_run_summary(
        path=(
            output_directory
            / "run_summary.json"
        ),
        payload=summary,
    )

    print()
    print(
        "Checkpoint reload verification passed."
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()