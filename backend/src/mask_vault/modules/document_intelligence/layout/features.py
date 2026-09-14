"""Aligned learned feature representations for document layout tokens."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mask_vault.modules.document_intelligence.layout.alignment import (
    LayoutLMv3AlignmentResult,
)


@dataclass(frozen=True, slots=True)
class LayoutTokenFeature:
    """One learned feature vector mapped to a Mask-Vault layout token."""

    layout_token_index: int
    subword_count: int
    feature_vector: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class LayoutTokenFeatureBatch:
    """Aligned LayoutLMv3 features for one page."""

    hidden_size: int
    features: tuple[LayoutTokenFeature, ...]
    unmapped_layout_token_indices: tuple[int, ...]


def pool_layout_token_features(
    *,
    hidden_state: torch.Tensor,
    alignment: LayoutLMv3AlignmentResult,
) -> LayoutTokenFeatureBatch:
    """Mean-pool textual subword representations per layout token."""

    if hidden_state.ndim != 2:
        raise ValueError("hidden_state must have shape [sequence_length, hidden_size].")

    sequence_length = int(hidden_state.shape[0])

    hidden_size = int(hidden_state.shape[1])

    grouped_positions: dict[
        int,
        list[int],
    ] = {}

    for item in alignment.alignments:
        if item.sequence_index < 0 or item.sequence_index >= sequence_length:
            raise ValueError("Alignment sequence index exceeds the encoder hidden-state sequence.")

        grouped_positions.setdefault(
            item.layout_token_index,
            [],
        ).append(item.sequence_index)

    features: list[LayoutTokenFeature] = []

    for layout_token_index in alignment.mapped_layout_token_indices:
        positions = grouped_positions.get(layout_token_index)

        if not positions:
            raise ValueError("Mapped layout token has no aligned transformer positions.")

        token_state = hidden_state[positions, :]

        pooled = token_state.mean(dim=0)

        if not torch.isfinite(pooled).all():
            raise ValueError("Non-finite values found in pooled LayoutLMv3 features.")

        features.append(
            LayoutTokenFeature(
                layout_token_index=(layout_token_index),
                subword_count=len(positions),
                feature_vector=tuple(float(value) for value in pooled.detach().cpu().tolist()),
            )
        )

    return LayoutTokenFeatureBatch(
        hidden_size=hidden_size,
        features=tuple(features),
        unmapped_layout_token_indices=(alignment.unmapped_layout_token_indices),
    )
