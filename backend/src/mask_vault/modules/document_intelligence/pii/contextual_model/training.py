"""Training and validation utilities for the contextual PII model."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    MODEL_LABELS,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.sequence_model import (
    ContextualPiiModel,
)


@dataclass(frozen=True)
class TrainingConfig:
    """Frozen V1 contextual PII training configuration."""

    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    maximum_epochs: int = 20
    early_stopping_patience: int = 3
    maximum_gradient_norm: float = 5.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError(
                "learning_rate must be greater than zero.",
            )

        if self.weight_decay < 0.0:
            raise ValueError(
                "weight_decay cannot be negative.",
            )

        if self.maximum_epochs < 1:
            raise ValueError(
                "maximum_epochs must be at least 1.",
            )

        if self.early_stopping_patience < 1:
            raise ValueError(
                "early_stopping_patience must be at least 1.",
            )

        if self.maximum_gradient_norm <= 0.0:
            raise ValueError(
                "maximum_gradient_norm must be greater than zero.",
            )


@dataclass(frozen=True)
class EntityMetrics:
    """Entity-level precision, recall, and F1."""

    precision: float
    recall: float
    f1: float
    true_positive: int
    false_positive: int
    false_negative: int


@dataclass(frozen=True)
class EvaluationMetrics:
    """Validation metrics for one evaluation pass."""

    loss: float
    micro: EntityMetrics
    macro_f1: float
    per_entity: dict[str, EntityMetrics]


@dataclass(frozen=True)
class EpochResult:
    """Training and validation result for one epoch."""

    epoch: int
    training_loss: float
    validation_loss: float
    validation_micro_f1: float
    validation_macro_f1: float


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a complete training run."""

    best_epoch: int
    best_validation_macro_f1: float
    epochs_completed: int
    stopped_early: bool
    history: list[EpochResult]


@dataclass(frozen=True)
class _EntitySpan:
    entity_type: str
    start: int
    end: int


def set_training_seed(
    seed: int,
) -> None:
    """Set reproducible random seeds used by the trainer."""

    random.seed(
        seed,
    )

    torch.manual_seed(
        seed,
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed,
        )


def _safe_divide(
    numerator: int,
    denominator: int,
) -> float:
    if denominator == 0:
        return 0.0

    return numerator / denominator


def _metrics_from_counts(
    *,
    true_positive: int,
    false_positive: int,
    false_negative: int,
) -> EntityMetrics:
    precision = _safe_divide(
        true_positive,
        true_positive + false_positive,
    )

    recall = _safe_divide(
        true_positive,
        true_positive + false_negative,
    )

    f1 = (
        0.0
        if precision + recall == 0.0
        else (
            2.0
            * precision
            * recall
            / (precision + recall)
        )
    )

    return EntityMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
    )


def _extract_entities(
    label_ids: Sequence[int],
) -> set[_EntitySpan]:
    """Convert one BIO label sequence into entity spans."""

    entities: set[_EntitySpan] = set()

    current_type: str | None = None
    current_start: int | None = None

    def close_entity(
        end: int,
    ) -> None:
        nonlocal current_type
        nonlocal current_start

        if (
            current_type is not None
            and current_start is not None
        ):
            entities.add(
                _EntitySpan(
                    entity_type=current_type,
                    start=current_start,
                    end=end,
                )
            )

        current_type = None
        current_start = None

    for position, label_id in enumerate(
        label_ids,
    ):
        if (
            label_id < 0
            or label_id >= len(MODEL_LABELS)
        ):
            raise ValueError(
                "Label identifier is outside "
                "the contextual PII label space.",
            )

        label = MODEL_LABELS[
            label_id
        ].value

        if label == "O":
            close_entity(
                position,
            )
            continue

        prefix, entity_type = label.split(
            "-",
            maxsplit=1,
        )

        if prefix == "B":
            close_entity(
                position,
            )

            current_type = entity_type
            current_start = position
            continue

        if prefix != "I":
            raise ValueError(
                f"Unsupported BIO label: {label}",
            )

        if (
            current_type is None
            or current_start is None
            or current_type != entity_type
        ):
            close_entity(
                position,
            )

            current_type = entity_type
            current_start = position

    close_entity(
        len(label_ids),
    )

    return entities


def calculate_entity_metrics(
    *,
    gold_sequences: Sequence[Sequence[int]],
    predicted_sequences: Sequence[Sequence[int]],
) -> tuple[
    EntityMetrics,
    float,
    dict[str, EntityMetrics],
]:
    """Calculate exact-match entity-level metrics."""

    if len(gold_sequences) != len(
        predicted_sequences
    ):
        raise ValueError(
            "Gold and predicted sequence counts must match.",
        )

    entity_types = [
        "PERSON_NAME",
        "ORGANIZATION",
        "LOCATION",
    ]

    total_true_positive = 0
    total_false_positive = 0
    total_false_negative = 0

    per_entity_counts = {
        entity_type: {
            "true_positive": 0,
            "false_positive": 0,
            "false_negative": 0,
        }
        for entity_type in entity_types
    }

    for gold_ids, predicted_ids in zip(
        gold_sequences,
        predicted_sequences,
        strict=True,
    ):
        if len(gold_ids) != len(
            predicted_ids
        ):
            raise ValueError(
                "Gold and predicted token counts must match.",
            )

        gold_entities = _extract_entities(
            gold_ids,
        )

        predicted_entities = _extract_entities(
            predicted_ids,
        )

        true_positive_entities = (
            gold_entities
            & predicted_entities
        )

        false_positive_entities = (
            predicted_entities
            - gold_entities
        )

        false_negative_entities = (
            gold_entities
            - predicted_entities
        )

        total_true_positive += len(
            true_positive_entities
        )

        total_false_positive += len(
            false_positive_entities
        )

        total_false_negative += len(
            false_negative_entities
        )

        for entity in true_positive_entities:
            per_entity_counts[
                entity.entity_type
            ][
                "true_positive"
            ] += 1

        for entity in false_positive_entities:
            per_entity_counts[
                entity.entity_type
            ][
                "false_positive"
            ] += 1

        for entity in false_negative_entities:
            per_entity_counts[
                entity.entity_type
            ][
                "false_negative"
            ] += 1

    micro = _metrics_from_counts(
        true_positive=total_true_positive,
        false_positive=total_false_positive,
        false_negative=total_false_negative,
    )

    per_entity = {
        entity_type: _metrics_from_counts(
            true_positive=counts[
                "true_positive"
            ],
            false_positive=counts[
                "false_positive"
            ],
            false_negative=counts[
                "false_negative"
            ],
        )
        for entity_type, counts in per_entity_counts.items()
    }

    macro_f1 = sum(
        metrics.f1
        for metrics in per_entity.values()
    ) / len(
        per_entity
    )

    return (
        micro,
        macro_f1,
        per_entity,
    )


def _move_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    required = (
        "word_ids",
        "character_ids",
        "label_ids",
        "mask",
        "lengths",
    )

    tensors: dict[
        str,
        torch.Tensor,
    ] = {}

    for key in required:
        value = batch.get(
            key,
        )

        if not isinstance(
            value,
            torch.Tensor,
        ):
            raise TypeError(
                f"Batch field {key!r} must be a torch.Tensor.",
            )

        tensors[
            key
        ] = value.to(
            device,
        )

    return tensors


def train_one_epoch(
    *,
    model: ContextualPiiModel,
    batches: Iterable[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    maximum_gradient_norm: float,
) -> float:
    """Train for one epoch and return mean batch loss."""

    model.train()

    total_loss = 0.0
    batch_count = 0

    for batch in batches:
        tensors = _move_batch_to_device(
            batch,
            device,
        )

        optimizer.zero_grad(
            set_to_none=True,
        )

        loss = model.loss(
            word_ids=tensors[
                "word_ids"
            ],
            character_ids=tensors[
                "character_ids"
            ],
            lengths=tensors[
                "lengths"
            ],
            mask=tensors[
                "mask"
            ],
            label_ids=tensors[
                "label_ids"
            ],
        )

        if not bool(
            torch.isfinite(
                loss
            ).item()
        ):
            raise RuntimeError(
                "Training produced a non-finite loss.",
            )

        torch.autograd.backward(
            loss,
        )

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=maximum_gradient_norm,
        )

        optimizer.step()

        total_loss += float(
            loss.detach().item()
        )

        batch_count += 1

    if batch_count == 0:
        raise ValueError(
            "Training loader produced no batches.",
        )

    return (
        total_loss
        / batch_count
    )


def evaluate_model(
    *,
    model: ContextualPiiModel,
    batches: Iterable[dict[str, Any]],
    device: torch.device,
) -> EvaluationMetrics:
    """Evaluate loss and exact entity-level metrics."""

    model.eval()

    total_loss = 0.0
    batch_count = 0

    gold_sequences: list[
        list[int]
    ] = []

    predicted_sequences: list[
        list[int]
    ] = []

    with torch.no_grad():
        for batch in batches:
            tensors = _move_batch_to_device(
                batch,
                device,
            )

            loss = model.loss(
                word_ids=tensors[
                    "word_ids"
                ],
                character_ids=tensors[
                    "character_ids"
                ],
                lengths=tensors[
                    "lengths"
                ],
                mask=tensors[
                    "mask"
                ],
                label_ids=tensors[
                    "label_ids"
                ],
            )

            if not bool(
                torch.isfinite(
                    loss
                ).item()
            ):
                raise RuntimeError(
                    "Validation produced a non-finite loss.",
                )

            paths = model.decode(
                word_ids=tensors[
                    "word_ids"
                ],
                character_ids=tensors[
                    "character_ids"
                ],
                lengths=tensors[
                    "lengths"
                ],
                mask=tensors[
                    "mask"
                ],
            )

            lengths = tensors[
                "lengths"
            ].detach().cpu()

            labels = tensors[
                "label_ids"
            ].detach().cpu()

            for index, path in enumerate(
                paths,
            ):
                sequence_length = int(
                    lengths[
                        index
                    ].item()
                )

                gold = labels[
                    index,
                    :sequence_length,
                ].tolist()

                gold_sequences.append(
                    [
                        int(value)
                        for value in gold
                    ]
                )

                predicted_sequences.append(
                    path,
                )

            total_loss += float(
                loss.detach().item()
            )

            batch_count += 1

    if batch_count == 0:
        raise ValueError(
            "Validation loader produced no batches.",
        )

    (
        micro,
        macro_f1,
        per_entity,
    ) = calculate_entity_metrics(
        gold_sequences=gold_sequences,
        predicted_sequences=predicted_sequences,
    )

    return EvaluationMetrics(
        loss=total_loss / batch_count,
        micro=micro,
        macro_f1=macro_f1,
        per_entity=per_entity,
    )


def _save_checkpoint(
    *,
    path: Path,
    model: ContextualPiiModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    validation: EvaluationMetrics,
    training_config: TrainingConfig,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "schema_version": "1.0",
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "encoder_config": model.config.model_dump(),
            "training_config": asdict(
                training_config
            ),
            "validation_macro_f1": (
                validation.macro_f1
            ),
            "validation_micro_f1": (
                validation.micro.f1
            ),
            "validation_loss": (
                validation.loss
            ),
        },
        path,
    )


def _write_history(
    *,
    path: Path,
    result: TrainingResult,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "best_epoch": result.best_epoch,
        "best_validation_macro_f1": (
            result.best_validation_macro_f1
        ),
        "epochs_completed": result.epochs_completed,
        "stopped_early": result.stopped_early,
        "history": [
            asdict(
                epoch
            )
            for epoch in result.history
        ],
    }

    path.write_text(
        json.dumps(
            payload,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def train_model(
    *,
    model: ContextualPiiModel,
    training_batches: Iterable[dict[str, Any]],
    validation_batches: Iterable[dict[str, Any]],
    device: torch.device,
    checkpoint_path: Path,
    history_path: Path,
    config: TrainingConfig | None = None,
) -> TrainingResult:
    """Train with validation, checkpointing, and early stopping."""

    training_config = (
        config
        if config is not None
        else TrainingConfig()
    )

    set_training_seed(
        training_config.seed,
    )

    model.to(
        device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[
        EpochResult
    ] = []

    stopped_early = False

    for epoch in range(
        1,
        training_config.maximum_epochs + 1,
    ):
        training_loss = train_one_epoch(
            model=model,
            batches=training_batches,
            optimizer=optimizer,
            device=device,
            maximum_gradient_norm=(
                training_config.maximum_gradient_norm
            ),
        )

        validation = evaluate_model(
            model=model,
            batches=validation_batches,
            device=device,
        )

        history.append(
            EpochResult(
                epoch=epoch,
                training_loss=training_loss,
                validation_loss=validation.loss,
                validation_micro_f1=(
                    validation.micro.f1
                ),
                validation_macro_f1=(
                    validation.macro_f1
                ),
            )
        )

        if validation.macro_f1 > best_macro_f1:
            best_macro_f1 = validation.macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            _save_checkpoint(
                path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                validation=validation,
                training_config=training_config,
            )
        else:
            epochs_without_improvement += 1

            if (
                epochs_without_improvement
                >= training_config.early_stopping_patience
            ):
                stopped_early = True
                break

    result = TrainingResult(
        best_epoch=best_epoch,
        best_validation_macro_f1=best_macro_f1,
        epochs_completed=len(
            history
        ),
        stopped_early=stopped_early,
        history=history,
    )

    _write_history(
        path=history_path,
        result=result,
    )

    return result