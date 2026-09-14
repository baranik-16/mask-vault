"""Tests for aligned LayoutLMv3 feature pooling."""

import pytest
import torch

from mask_vault.modules.document_intelligence.layout.alignment import (
    build_layoutlmv3_alignment,
)
from mask_vault.modules.document_intelligence.layout.features import (
    pool_layout_token_features,
)


def test_mean_pools_subwords_for_each_layout_token() -> None:
    alignment = build_layoutlmv3_alignment(
        word_ids=[
            None,
            0,
            1,
            1,
            2,
            None,
        ],
        attention_mask=[
            1,
            1,
            1,
            1,
            1,
            1,
        ],
        layout_token_indices=(
            10,
            11,
            12,
        ),
    )

    hidden_state = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [2.0, 4.0],
            [4.0, 8.0],
            [6.0, 12.0],
            [0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    result = pool_layout_token_features(
        hidden_state=hidden_state,
        alignment=alignment,
    )

    assert result.hidden_size == 2
    assert len(result.features) == 3

    assert result.features[0].layout_token_index == 10

    assert result.features[0].subword_count == 1

    assert result.features[0].feature_vector == pytest.approx((1.0, 2.0))

    assert result.features[1].layout_token_index == 11

    assert result.features[1].subword_count == 2

    assert result.features[1].feature_vector == pytest.approx((3.0, 6.0))

    assert result.features[2].feature_vector == pytest.approx((6.0, 12.0))


def test_preserves_unmapped_layout_tokens() -> None:
    alignment = build_layoutlmv3_alignment(
        word_ids=[
            None,
            0,
            None,
        ],
        attention_mask=[
            1,
            1,
            1,
        ],
        layout_token_indices=(
            4,
            5,
        ),
    )

    hidden_state = torch.ones(
        (3, 4),
        dtype=torch.float32,
    )

    result = pool_layout_token_features(
        hidden_state=hidden_state,
        alignment=alignment,
    )

    assert len(result.features) == 1

    assert result.unmapped_layout_token_indices == (5,)


def test_rejects_invalid_hidden_state_shape() -> None:
    alignment = build_layoutlmv3_alignment(
        word_ids=[
            None,
            0,
            None,
        ],
        attention_mask=[
            1,
            1,
            1,
        ],
        layout_token_indices=(0,),
    )

    hidden_state = torch.ones(
        (1, 3, 4),
        dtype=torch.float32,
    )

    with pytest.raises(
        ValueError,
        match="sequence_length",
    ):
        pool_layout_token_features(
            hidden_state=hidden_state,
            alignment=alignment,
        )
