"""Tests for LayoutLMv3 word/subword alignment."""

import pytest

from mask_vault.modules.document_intelligence.layout.alignment import (
    build_layoutlmv3_alignment,
)


def test_maps_subwords_to_original_layout_tokens() -> None:
    result = build_layoutlmv3_alignment(
        word_ids=[
            None,
            0,
            1,
            1,
            2,
            3,
            3,
            None,
            None,
        ],
        attention_mask=[
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
        ],
        layout_token_indices=(
            10,
            11,
            12,
            13,
        ),
    )

    assert [item.layout_token_index for item in result.alignments] == [
        10,
        11,
        11,
        12,
        13,
        13,
    ]

    assert [item.is_first_subword for item in result.alignments] == [
        True,
        True,
        False,
        True,
        True,
        False,
    ]

    assert result.mapped_layout_token_indices == (10, 11, 12, 13)

    assert result.unmapped_layout_token_indices == ()


def test_reports_layout_tokens_lost_to_truncation() -> None:
    result = build_layoutlmv3_alignment(
        word_ids=[
            None,
            0,
            1,
            None,
        ],
        attention_mask=[
            1,
            1,
            1,
            1,
        ],
        layout_token_indices=(
            4,
            5,
            6,
        ),
    )

    assert result.mapped_layout_token_indices == (4, 5)

    assert result.unmapped_layout_token_indices == (6,)


def test_rejects_out_of_range_word_id() -> None:
    with pytest.raises(
        ValueError,
        match="outside",
    ):
        build_layoutlmv3_alignment(
            word_ids=[
                None,
                4,
            ],
            attention_mask=[
                1,
                1,
            ],
            layout_token_indices=(
                0,
                1,
            ),
        )


def test_rejects_mismatched_sequence_lengths() -> None:
    with pytest.raises(
        ValueError,
        match="equal length",
    ):
        build_layoutlmv3_alignment(
            word_ids=[
                None,
                0,
            ],
            attention_mask=[
                1,
            ],
            layout_token_indices=(0,),
        )
