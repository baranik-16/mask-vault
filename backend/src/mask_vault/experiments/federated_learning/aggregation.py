"""Federated parameter aggregation for contained evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from mask_vault.experiments.federated_learning.types import (
    ClientUpdate,
    ModelState,
)


def clone_model_state(
    state: Mapping[str, torch.Tensor],
) -> ModelState:
    """Detach and clone model state without retaining graph references."""

    if not state:
        raise ValueError(
            "Model state must not be empty."
        )

    return {
        name: tensor.detach().clone()
        for name, tensor in state.items()
    }


def model_state_bytes(
    state: Mapping[str, torch.Tensor],
) -> int:
    """Return serialized tensor payload size before protocol overhead."""

    return sum(
        tensor.numel()
        * tensor.element_size()
        for tensor in state.values()
    )


def fedavg(
    updates: Sequence[ClientUpdate],
) -> ModelState:
    """Perform sample-count weighted federated averaging."""

    _validate_updates(
        updates
    )

    first = updates[0]

    total_samples = sum(
        update.sample_count
        for update in updates
    )

    aggregated: ModelState = {}

    for name in first.state:
        reference = first.state[
            name
        ]

        if (
            reference.is_floating_point()
            or reference.is_complex()
        ):
            value = torch.zeros_like(
                reference
            )

            for update in updates:
                value = value + (
                    update.state[
                        name
                    ]
                    * (
                        update.sample_count
                        / total_samples
                    )
                )

            aggregated[
                name
            ] = value
            continue

        _require_identical_non_floating_tensor(
            name=name,
            updates=updates,
        )

        aggregated[
            name
        ] = reference.detach().clone()

    return aggregated


def masked_fedavg(
    updates: Sequence[ClientUpdate],
    *,
    seed: int,
) -> ModelState:
    """Simulate pairwise additive masking before weighted aggregation.

    This models the cancellation property used by secure-aggregation
    protocols. It is an evaluation simulation, not a production
    cryptographic SecAgg or SecAgg+ implementation.
    """

    _validate_updates(
        updates
    )

    first = updates[0]

    total_samples = sum(
        update.sample_count
        for update in updates
    )

    masked_payloads = [
        {
            name: (
                tensor.detach().clone()
                * update.sample_count
                if (
                    tensor.is_floating_point()
                    or tensor.is_complex()
                )
                else tensor.detach().clone()
            )
            for name, tensor in update.state.items()
        }
        for update in updates
    ]

    floating_names = [
        name
        for name, tensor in first.state.items()
        if (
            tensor.is_floating_point()
            or tensor.is_complex()
        )
    ]

    generator = torch.Generator(
        device="cpu"
    )

    generator.manual_seed(
        seed
    )

    for left_index in range(
        len(updates)
    ):
        for right_index in range(
            left_index + 1,
            len(updates),
        ):
            for name in floating_names:
                reference = first.state[
                    name
                ]

                mask = torch.randn(
                    reference.shape,
                    dtype=reference.dtype,
                    generator=generator,
                    device="cpu",
                ).to(
                    device=reference.device
                )

                masked_payloads[
                    left_index
                ][
                    name
                ] = (
                    masked_payloads[
                        left_index
                    ][
                        name
                    ]
                    + mask
                )

                masked_payloads[
                    right_index
                ][
                    name
                ] = (
                    masked_payloads[
                        right_index
                    ][
                        name
                    ]
                    - mask
                )

    aggregated: ModelState = {}

    for name, reference in first.state.items():
        if (
            reference.is_floating_point()
            or reference.is_complex()
        ):
            summed = torch.zeros_like(
                reference
            )

            for payload in masked_payloads:
                summed = (
                    summed
                    + payload[
                        name
                    ]
                )

            aggregated[
                name
            ] = (
                summed
                / total_samples
            )

            continue

        _require_identical_non_floating_tensor(
            name=name,
            updates=updates,
        )

        aggregated[
            name
        ] = reference.detach().clone()

    return aggregated


def round_communication_bytes(
    *,
    global_state: Mapping[str, torch.Tensor],
    client_count: int,
) -> int:
    """Estimate one full-model download + upload per client."""

    if client_count < 1:
        raise ValueError(
            "client_count must be at least 1."
        )

    model_bytes = model_state_bytes(
        global_state
    )

    return (
        model_bytes
        * client_count
        * 2
    )


def _validate_updates(
    updates: Sequence[ClientUpdate],
) -> None:
    if not updates:
        raise ValueError(
            "At least one client update is required."
        )

    expected_keys = tuple(
        updates[0].state.keys()
    )

    for update in updates:
        if (
            tuple(
                update.state.keys()
            )
            != expected_keys
        ):
            raise ValueError(
                "All client model states must "
                "have identical keys and ordering."
            )

        for name in expected_keys:
            reference = updates[
                0
            ].state[
                name
            ]

            candidate = update.state[
                name
            ]

            if (
                candidate.shape
                != reference.shape
            ):
                raise ValueError(
                    "Client tensor shapes differ "
                    f"for {name!r}."
                )

            if (
                candidate.dtype
                != reference.dtype
            ):
                raise ValueError(
                    "Client tensor dtypes differ "
                    f"for {name!r}."
                )

            if (
                candidate.device
                != reference.device
            ):
                raise ValueError(
                    "Client tensor devices differ "
                    f"for {name!r}."
                )


def _require_identical_non_floating_tensor(
    *,
    name: str,
    updates: Sequence[ClientUpdate],
) -> None:
    reference = updates[
        0
    ].state[
        name
    ]

    for update in updates[
        1:
    ]:
        if not torch.equal(
            update.state[
                name
            ],
            reference,
        ):
            raise ValueError(
                "Non-floating model state must remain "
                "identical across clients: "
                f"{name!r}."
            )
