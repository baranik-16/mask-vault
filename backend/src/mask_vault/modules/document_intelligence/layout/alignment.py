"""Safe alignment between LayoutLMv3 subwords and Mask-Vault layout tokens."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LayoutLMv3SubwordAlignment:
    """One textual transformer position mapped to a layout token."""

    sequence_index: int
    word_index: int
    layout_token_index: int
    is_first_subword: bool


@dataclass(frozen=True, slots=True)
class LayoutLMv3AlignmentResult:
    """Complete textual alignment for one encoded page."""

    alignments: tuple[
        LayoutLMv3SubwordAlignment,
        ...,
    ]

    mapped_layout_token_indices: tuple[int, ...]
    unmapped_layout_token_indices: tuple[int, ...]


def build_layoutlmv3_alignment(
    *,
    word_ids: list[int | None],
    attention_mask: list[int],
    layout_token_indices: tuple[int, ...],
) -> LayoutLMv3AlignmentResult:
    """Map tokenizer word IDs safely back to Mask-Vault layout tokens."""

    if len(word_ids) != len(attention_mask):
        raise ValueError("word_ids and attention_mask must have equal length.")

    if len(set(layout_token_indices)) != len(layout_token_indices):
        raise ValueError("Layout token indices must be unique.")

    seen_word_ids: set[int] = set()
    mapped_layout_indices: set[int] = set()

    alignments: list[LayoutLMv3SubwordAlignment] = []

    for sequence_index, (
        word_id,
        attention_value,
    ) in enumerate(
        zip(
            word_ids,
            attention_mask,
            strict=True,
        )
    ):
        if attention_value not in (0, 1):
            raise ValueError("Attention mask values must be 0 or 1.")

        if attention_value == 0:
            continue

        # Special tokens such as <s> and </s> have no source word.
        if word_id is None:
            continue

        if word_id < 0 or word_id >= len(layout_token_indices):
            raise ValueError("Tokenizer word ID is outside the prepared layout-unit range.")

        layout_token_index = layout_token_indices[word_id]

        is_first_subword = word_id not in seen_word_ids

        alignments.append(
            LayoutLMv3SubwordAlignment(
                sequence_index=sequence_index,
                word_index=word_id,
                layout_token_index=(layout_token_index),
                is_first_subword=(is_first_subword),
            )
        )

        seen_word_ids.add(word_id)
        mapped_layout_indices.add(layout_token_index)

    unmapped = tuple(index for index in layout_token_indices if index not in mapped_layout_indices)

    return LayoutLMv3AlignmentResult(
        alignments=tuple(alignments),
        mapped_layout_token_indices=tuple(
            index for index in layout_token_indices if index in mapped_layout_indices
        ),
        unmapped_layout_token_indices=unmapped,
    )
