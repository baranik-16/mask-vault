"""Tests for contained federated model aggregation."""

from __future__ import annotations

import pytest
import torch

from mask_vault.experiments.federated_learning.aggregation import (
    fedavg,
    masked_fedavg,
    model_state_bytes,
    round_communication_bytes,
)
from mask_vault.experiments.federated_learning.types import (
    ClientUpdate,
)


def _update(
    client_id: str,
    *,
    sample_count: int,
    weight: list[float],
) -> ClientUpdate:
    return ClientUpdate(
        client_id=client_id,
        sample_count=sample_count,
        state={
            "weight": torch.tensor(
                weight,
                dtype=torch.float32,
            ),
            "constraint": torch.tensor(
                [1, 0],
                dtype=torch.int64,
            ),
        },
    )


def test_fedavg_is_sample_weighted() -> None:
    result = fedavg(
        [
            _update(
                "client-a",
                sample_count=1,
                weight=[1.0, 5.0],
            ),
            _update(
                "client-b",
                sample_count=3,
                weight=[5.0, 1.0],
            ),
        ]
    )

    assert torch.allclose(
        result["weight"],
        torch.tensor(
            [4.0, 2.0],
            dtype=torch.float32,
        ),
    )

    assert torch.equal(
        result["constraint"],
        torch.tensor(
            [1, 0],
            dtype=torch.int64,
        ),
    )


def test_masked_fedavg_recovers_same_aggregate() -> None:
    updates = [
        _update(
            "client-a",
            sample_count=5,
            weight=[1.0, 2.0],
        ),
        _update(
            "client-b",
            sample_count=3,
            weight=[4.0, 6.0],
        ),
        _update(
            "client-c",
            sample_count=2,
            weight=[9.0, 3.0],
        ),
    ]

    plain = fedavg(
        updates
    )

    masked = masked_fedavg(
        updates,
        seed=42,
    )

    assert torch.allclose(
        masked["weight"],
        plain["weight"],
        atol=1e-6,
        rtol=1e-6,
    )

    assert torch.equal(
        masked["constraint"],
        plain["constraint"],
    )


def test_non_floating_state_must_match() -> None:
    first = _update(
        "client-a",
        sample_count=1,
        weight=[1.0, 2.0],
    )

    second = ClientUpdate(
        client_id="client-b",
        sample_count=1,
        state={
            "weight": torch.tensor(
                [3.0, 4.0],
                dtype=torch.float32,
            ),
            "constraint": torch.tensor(
                [0, 1],
                dtype=torch.int64,
            ),
        },
    )

    with pytest.raises(
        ValueError,
        match="Non-floating",
    ):
        fedavg(
            [
                first,
                second,
            ]
        )


def test_communication_estimate_counts_upload_and_download() -> None:
    state = {
        "weight": torch.zeros(
            10,
            dtype=torch.float32,
        ),
    }

    assert model_state_bytes(
        state
    ) == 40

    assert round_communication_bytes(
        global_state=state,
        client_count=4,
    ) == 320


def test_client_update_rejects_zero_samples() -> None:
    with pytest.raises(
        ValueError,
        match="sample_count",
    ):
        ClientUpdate(
            client_id="client-a",
            sample_count=0,
            state={
                "weight": torch.zeros(
                    1
                ),
            },
        )
