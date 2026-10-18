"""Contracts for contained federated-learning experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch

type ModelState = dict[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class ClientUpdate:
    """One local model update without any raw client records."""

    client_id: str
    sample_count: int
    state: ModelState

    def __post_init__(self) -> None:
        if not self.client_id.strip():
            raise ValueError(
                "client_id must not be empty."
            )

        if self.sample_count < 1:
            raise ValueError(
                "sample_count must be at least 1."
            )

        if not self.state:
            raise ValueError(
                "Client model state must not be empty."
            )
