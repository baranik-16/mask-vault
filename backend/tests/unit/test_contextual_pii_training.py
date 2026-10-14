"""Tests for contextual PII training and evaluation."""

from pathlib import Path

import torch

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiTag,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    LABEL_TO_ID,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.model import (
    ContextualPiiEncoderConfig,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.sequence_model import (
    ContextualPiiModel,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.training import (
    TrainingConfig,
    calculate_entity_metrics,
    evaluate_model,
    train_model,
)


def _label(
    tag: ContextualPiiTag,
) -> int:
    return LABEL_TO_ID[
        tag
    ]


def _model() -> ContextualPiiModel:
    config = ContextualPiiEncoderConfig(
        token_vocabulary_size=40,
        character_vocabulary_size=50,
        token_padding_id=0,
        token_unknown_id=1,
        character_padding_id=0,
        word_embedding_dim=16,
        character_embedding_dim=8,
        character_channels=12,
        character_kernel_size=3,
        lstm_hidden_size=10,
        dropout=0.0,
        word_dropout=0.0,
    )

    return ContextualPiiModel(
        config,
    )


def _batch() -> dict[str, object]:
    return {
        "record_ids": [
            "record-1",
            "record-2",
        ],
        "word_ids": torch.tensor(
            [
                [2, 3, 4],
                [5, 6, 0],
            ],
            dtype=torch.long,
        ),
        "character_ids": torch.tensor(
            [
                [
                    [2, 3, 4],
                    [5, 6, 7],
                    [8, 9, 10],
                ],
                [
                    [11, 12, 13],
                    [14, 15, 16],
                    [0, 0, 0],
                ],
            ],
            dtype=torch.long,
        ),
        "label_ids": torch.tensor(
            [
                [
                    _label(
                        ContextualPiiTag.B_PERSON_NAME,
                    ),
                    _label(
                        ContextualPiiTag.I_PERSON_NAME,
                    ),
                    _label(
                        ContextualPiiTag.OUTSIDE,
                    ),
                ],
                [
                    _label(
                        ContextualPiiTag.B_LOCATION,
                    ),
                    _label(
                        ContextualPiiTag.OUTSIDE,
                    ),
                    _label(
                        ContextualPiiTag.OUTSIDE,
                    ),
                ],
            ],
            dtype=torch.long,
        ),
        "mask": torch.tensor(
            [
                [True, True, True],
                [True, True, False],
            ],
            dtype=torch.bool,
        ),
        "lengths": torch.tensor(
            [3, 2],
            dtype=torch.long,
        ),
    }


def test_entity_metrics_are_exact_match() -> None:
    gold = [
        [
            _label(
                ContextualPiiTag.B_PERSON_NAME,
            ),
            _label(
                ContextualPiiTag.I_PERSON_NAME,
            ),
            _label(
                ContextualPiiTag.OUTSIDE,
            ),
            _label(
                ContextualPiiTag.B_LOCATION,
            ),
        ]
    ]

    predicted = [
        [
            _label(
                ContextualPiiTag.B_PERSON_NAME,
            ),
            _label(
                ContextualPiiTag.I_PERSON_NAME,
            ),
            _label(
                ContextualPiiTag.OUTSIDE,
            ),
            _label(
                ContextualPiiTag.OUTSIDE,
            ),
        ]
    ]

    micro, macro_f1, per_entity = (
        calculate_entity_metrics(
            gold_sequences=gold,
            predicted_sequences=predicted,
        )
    )

    assert micro.true_positive == 1
    assert micro.false_positive == 0
    assert micro.false_negative == 1
    assert micro.precision == 1.0
    assert micro.recall == 0.5

    assert (
        per_entity[
            "PERSON_NAME"
        ].f1
        == 1.0
    )

    assert (
        per_entity[
            "LOCATION"
        ].false_negative
        == 1
    )

    assert 0.0 <= macro_f1 <= 1.0


def test_evaluation_returns_finite_loss() -> None:
    torch.manual_seed(
        42,
    )

    model = _model()

    metrics = evaluate_model(
        model=model,
        batches=[
            _batch(),
        ],
        device=torch.device(
            "cpu"
        ),
    )

    assert metrics.loss >= 0.0
    assert torch.isfinite(
        torch.tensor(
            metrics.loss
        )
    )

    assert 0.0 <= metrics.micro.f1 <= 1.0
    assert 0.0 <= metrics.macro_f1 <= 1.0


def test_training_writes_best_checkpoint_and_history(
    tmp_path: Path,
) -> None:
    torch.manual_seed(
        42,
    )

    model = _model()

    checkpoint_path = (
        tmp_path
        / "best.pt"
    )

    history_path = (
        tmp_path
        / "history.json"
    )

    result = train_model(
        model=model,
        training_batches=[
            _batch(),
        ],
        validation_batches=[
            _batch(),
        ],
        device=torch.device(
            "cpu"
        ),
        checkpoint_path=checkpoint_path,
        history_path=history_path,
        config=TrainingConfig(
            learning_rate=1e-3,
            maximum_epochs=2,
            early_stopping_patience=2,
            maximum_gradient_norm=5.0,
            seed=42,
        ),
    )

    assert checkpoint_path.exists()
    assert history_path.exists()

    assert result.best_epoch >= 1

    assert (
        0.0
        <= result.best_validation_macro_f1
        <= 1.0
    )

    assert 1 <= result.epochs_completed <= 2

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert "model_state_dict" in checkpoint
    assert "encoder_config" in checkpoint
    assert "training_config" in checkpoint