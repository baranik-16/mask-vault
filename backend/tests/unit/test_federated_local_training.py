"""Tests for federated local training with the real contextual model."""

from __future__ import annotations

import torch

from mask_vault.experiments.federated_learning.local_training import (
    LocalTrainingConfig,
    LocalTrainingStrategy,
    fedprox_penalty,
    train_local_client,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiTag,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    label_to_id,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.model import (
    ContextualPiiEncoderConfig,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.sequence_model import (
    ContextualPiiModel,
)


def _model() -> ContextualPiiModel:
    return ContextualPiiModel(
        ContextualPiiEncoderConfig(
            token_vocabulary_size=12,
            character_vocabulary_size=16,
            token_padding_id=0,
            token_unknown_id=1,
            character_padding_id=0,
            word_embedding_dim=8,
            character_embedding_dim=4,
            character_channels=4,
            character_kernel_size=2,
            lstm_hidden_size=8,
            dropout=0.0,
            word_dropout=0.0,
        )
    )


def _batch() -> dict[str, torch.Tensor]:
    outside = label_to_id(
        ContextualPiiTag.OUTSIDE
    )

    person = label_to_id(
        ContextualPiiTag.B_PERSON_NAME
    )

    return {
        "word_ids": torch.tensor(
            [
                [2, 3, 4, 5],
                [6, 7, 8, 0],
            ],
            dtype=torch.long,
        ),
        "character_ids": torch.tensor(
            [
                [
                    [2, 3, 0],
                    [4, 5, 0],
                    [6, 7, 0],
                    [8, 9, 0],
                ],
                [
                    [3, 4, 0],
                    [5, 6, 0],
                    [7, 8, 0],
                    [0, 0, 0],
                ],
            ],
            dtype=torch.long,
        ),
        "label_ids": torch.tensor(
            [
                [
                    person,
                    outside,
                    outside,
                    outside,
                ],
                [
                    outside,
                    person,
                    outside,
                    outside,
                ],
            ],
            dtype=torch.long,
        ),
        "mask": torch.tensor(
            [
                [True, True, True, True],
                [True, True, True, False],
            ],
            dtype=torch.bool,
        ),
        "lengths": torch.tensor(
            [4, 3],
            dtype=torch.long,
        ),
    }


def test_fedavg_local_training_updates_real_model() -> None:
    global_model = _model()

    original = {
        name: tensor.detach().clone()
        for name, tensor
        in global_model.state_dict().items()
    }

    result = train_local_client(
        client_id="client-bank",
        sample_count=2,
        global_model=global_model,
        batches=[
            _batch(),
        ],
        device=torch.device(
            "cpu"
        ),
        config=LocalTrainingConfig(
            strategy=(
                LocalTrainingStrategy.FEDAVG
            ),
            local_epochs=1,
            learning_rate=1e-2,
            weight_decay=0.0,
            maximum_gradient_norm=5.0,
            proximal_mu=0.0,
            seed=42,
        ),
    )

    assert result.update.client_id == "client-bank"
    assert result.update.sample_count == 2
    assert result.epochs_completed == 1
    assert result.mean_training_loss > 0.0

    changed = [
        name
        for name, tensor
        in result.update.state.items()
        if (
            tensor.is_floating_point()
            and not torch.equal(
                tensor,
                original[name],
            )
        )
    ]

    assert changed

    for name, tensor in original.items():
        assert torch.equal(
            global_model.state_dict()[
                name
            ],
            tensor,
        )


def test_fedprox_penalty_is_zero_at_global_state() -> None:
    model = _model()

    reference = {
        name: parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
    }

    penalty = fedprox_penalty(
        model=model,
        reference_parameters=reference,
    )

    assert float(
        penalty.item()
    ) == 0.0


def test_fedprox_penalty_detects_parameter_drift() -> None:
    model = _model()

    reference = {
        name: parameter.detach().clone()
        for name, parameter
        in model.named_parameters()
    }

    first_parameter = next(
        model.parameters()
    )

    with torch.no_grad():
        first_parameter.add_(
            1.0
        )

    penalty = fedprox_penalty(
        model=model,
        reference_parameters=reference,
    )

    assert float(
        penalty.item()
    ) > 0.0


def test_fedprox_local_training_runs_real_model() -> None:
    result = train_local_client(
        client_id="client-payslip",
        sample_count=2,
        global_model=_model(),
        batches=[
            _batch(),
        ],
        device=torch.device(
            "cpu"
        ),
        config=LocalTrainingConfig(
            strategy=(
                LocalTrainingStrategy.FEDPROX
            ),
            local_epochs=2,
            learning_rate=1e-2,
            weight_decay=0.0,
            maximum_gradient_norm=5.0,
            proximal_mu=0.1,
            seed=43,
        ),
    )

    assert result.epochs_completed == 2
    assert result.mean_training_loss > 0.0


def test_fedprox_requires_positive_mu() -> None:
    try:
        LocalTrainingConfig(
            strategy=(
                LocalTrainingStrategy.FEDPROX
            ),
            proximal_mu=0.0,
        )
    except ValueError as exc:
        assert "proximal_mu" in str(
            exc
        )
    else:
        raise AssertionError(
            "FedProx accepted zero proximal_mu."
        )
