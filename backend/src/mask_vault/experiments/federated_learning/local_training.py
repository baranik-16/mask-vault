"""Local client training for contained federated-learning experiments."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import torch

from mask_vault.experiments.federated_learning.aggregation import (
    clone_model_state,
)
from mask_vault.experiments.federated_learning.types import (
    ClientUpdate,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.sequence_model import (
    ContextualPiiModel,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.training import (
    set_training_seed,
)


class LocalTrainingStrategy(StrEnum):
    """Supported local optimization objectives."""

    FEDAVG = "fedavg"
    FEDPROX = "fedprox"


@dataclass(frozen=True, slots=True)
class LocalTrainingConfig:
    """Configuration for one federated client's local training."""

    strategy: LocalTrainingStrategy = LocalTrainingStrategy.FEDAVG
    local_epochs: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    maximum_gradient_norm: float = 5.0
    proximal_mu: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.local_epochs < 1:
            raise ValueError(
                "local_epochs must be at least 1."
            )

        if self.learning_rate <= 0.0:
            raise ValueError(
                "learning_rate must be greater than zero."
            )

        if self.weight_decay < 0.0:
            raise ValueError(
                "weight_decay cannot be negative."
            )

        if self.maximum_gradient_norm <= 0.0:
            raise ValueError(
                "maximum_gradient_norm must be greater than zero."
            )

        if self.proximal_mu < 0.0:
            raise ValueError(
                "proximal_mu cannot be negative."
            )

        if (
            self.strategy is LocalTrainingStrategy.FEDPROX
            and self.proximal_mu <= 0.0
        ):
            raise ValueError(
                "FedProx requires proximal_mu greater than zero."
            )

        if (
            self.strategy is LocalTrainingStrategy.FEDAVG
            and self.proximal_mu != 0.0
        ):
            raise ValueError(
                "FedAvg requires proximal_mu equal to zero."
            )


@dataclass(frozen=True, slots=True)
class LocalTrainingResult:
    """Safe aggregate output from one simulated federated client."""

    update: ClientUpdate
    mean_training_loss: float
    epochs_completed: int


def train_local_client(
    *,
    client_id: str,
    sample_count: int,
    global_model: ContextualPiiModel,
    batches: Iterable[dict[str, Any]],
    device: torch.device,
    config: LocalTrainingConfig,
) -> LocalTrainingResult:
    """Train one client from the supplied global model state."""

    if sample_count < 1:
        raise ValueError(
            "sample_count must be at least 1."
        )

    set_training_seed(
        config.seed
    )

    global_state = clone_model_state(
        global_model.state_dict()
    )

    local_model = ContextualPiiModel(
        global_model.config
    )

    local_model.load_state_dict(
        global_state
    )

    local_model.to(
        device
    )

    reference_parameters = {
        name: parameter.detach().clone().to(
            device
        )
        for name, parameter
        in global_model.named_parameters()
    }

    optimizer = torch.optim.AdamW(
        local_model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    epoch_losses: list[float] = []

    for _ in range(
        config.local_epochs
    ):
        epoch_losses.append(
            _train_one_local_epoch(
                model=local_model,
                batches=batches,
                optimizer=optimizer,
                device=device,
                maximum_gradient_norm=(
                    config.maximum_gradient_norm
                ),
                proximal_mu=(
                    config.proximal_mu
                ),
                reference_parameters=(
                    reference_parameters
                ),
            )
        )

    update = ClientUpdate(
        client_id=client_id,
        sample_count=sample_count,
        state=clone_model_state(
            local_model.state_dict()
        ),
    )

    return LocalTrainingResult(
        update=update,
        mean_training_loss=(
            sum(epoch_losses)
            / len(epoch_losses)
        ),
        epochs_completed=(
            config.local_epochs
        ),
    )


def fedprox_penalty(
    *,
    model: ContextualPiiModel,
    reference_parameters: dict[
        str,
        torch.Tensor,
    ],
) -> torch.Tensor:
    """Return squared L2 distance from the global model parameters."""

    penalty: torch.Tensor | None = None

    for name, parameter in model.named_parameters():
        reference = reference_parameters.get(
            name
        )

        if reference is None:
            raise ValueError(
                "Missing global reference parameter: "
                f"{name!r}."
            )

        if (
            reference.shape
            != parameter.shape
        ):
            raise ValueError(
                "Global reference parameter shape differs: "
                f"{name!r}."
            )

        component = torch.sum(
            (
                parameter
                - reference.to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                )
            )
            ** 2
        )

        penalty = (
            component
            if penalty is None
            else penalty + component
        )

    if penalty is None:
        raise ValueError(
            "Model contains no trainable parameters."
        )

    return penalty


def _train_one_local_epoch(
    *,
    model: ContextualPiiModel,
    batches: Iterable[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    maximum_gradient_norm: float,
    proximal_mu: float,
    reference_parameters: dict[
        str,
        torch.Tensor,
    ],
) -> float:
    model.train()

    total_loss = 0.0
    batch_count = 0

    for batch in batches:
        tensors = _move_batch_to_device(
            batch=batch,
            device=device,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        task_loss = model.loss(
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

        loss = task_loss

        if proximal_mu > 0.0:
            penalty = fedprox_penalty(
                model=model,
                reference_parameters=(
                    reference_parameters
                ),
            )

            loss = (
                task_loss
                + 0.5
                * proximal_mu
                * penalty
            )

        if not bool(
            torch.isfinite(
                loss
            ).item()
        ):
            raise RuntimeError(
                "Local federated training produced "
                "a non-finite loss."
            )

        torch.autograd.backward(
            loss
        )

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=(
                maximum_gradient_norm
            ),
        )

        optimizer.step()

        total_loss += float(
            loss.detach().item()
        )

        batch_count += 1

    if batch_count == 0:
        raise ValueError(
            "Local client produced no training batches."
        )

    return (
        total_loss
        / batch_count
    )


def _move_batch_to_device(
    *,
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
            key
        )

        if not isinstance(
            value,
            torch.Tensor,
        ):
            raise TypeError(
                f"Batch field {key!r} "
                "must be a torch.Tensor."
            )

        tensors[
            key
        ] = value.to(
            device
        )

    return tensors
