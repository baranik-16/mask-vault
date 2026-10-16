"""PyTorch tensor preparation for the contextual PII model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import Dataset

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    label_to_id,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    PAD_CHARACTER,
    PAD_TOKEN,
    UNK_CHARACTER,
    UNK_TOKEN,
    VocabularyArtifact,
)


@dataclass(frozen=True)
class EncodedSequence:
    """One contextual PII sequence encoded into model identifiers."""

    record_id: str
    word_ids: list[int]
    character_ids: list[list[int]]
    label_ids: list[int]


class ContextualPiiTensorDataset(Dataset[EncodedSequence]):
    """Encode canonical contextual PII records for PyTorch."""

    def __init__(
        self,
        records: list[ContextualPiiSequence],
        vocabulary: VocabularyArtifact,
        *,
        max_characters_per_token: int = 32,
    ) -> None:
        if max_characters_per_token < 1:
            raise ValueError(
                "max_characters_per_token must be at least 1.",
            )

        self._records = records
        self._vocabulary = vocabulary
        self._max_characters_per_token = (
            max_characters_per_token
        )

        self._word_unknown_id = (
            vocabulary.token_to_id[
                UNK_TOKEN
            ]
        )

        self._character_unknown_id = (
            vocabulary.character_to_id[
                UNK_CHARACTER
            ]
        )

    def __len__(self) -> int:
        return len(
            self._records,
        )

    def __getitem__(
        self,
        index: int,
    ) -> EncodedSequence:
        record = self._records[
            index
        ]

        word_ids = [
            self._vocabulary.token_to_id.get(
                token,
                self._word_unknown_id,
            )
            for token in record.tokens
        ]

        character_ids = [
            self._encode_characters(
                token,
            )
            for token in record.tokens
        ]

        label_ids = [
            label_to_id(
                label,
            )
            for label in record.labels
        ]

        return EncodedSequence(
            record_id=record.record_id,
            word_ids=word_ids,
            character_ids=character_ids,
            label_ids=label_ids,
        )

    def _encode_characters(
        self,
        token: str,
    ) -> list[int]:
        characters = token[
            : self._max_characters_per_token
        ]

        return [
            self._vocabulary.character_to_id.get(
                character,
                self._character_unknown_id,
            )
            for character in characters
        ]


def make_collate_fn(
    vocabulary: VocabularyArtifact,
) -> Any:
    """Create the variable-length batch collation function."""

    word_padding_id = vocabulary.token_to_id[
        PAD_TOKEN
    ]

    character_padding_id = vocabulary.character_to_id[
        PAD_CHARACTER
    ]

    outside_label_id = label_to_id(
        ContextualPiiTag.OUTSIDE,
    )

    def collate(
        batch: list[EncodedSequence],
    ) -> dict[str, Any]:
        if not batch:
            raise ValueError(
                "Cannot collate an empty contextual PII batch.",
            )

        batch_size = len(
            batch,
        )

        maximum_sequence_length = max(
            len(item.word_ids)
            for item in batch
        )

        maximum_character_length = max(
            (
                len(character_ids)
                for item in batch
                for character_ids in item.character_ids
            ),
            default=1,
        )

        word_ids = torch.full(
            (
                batch_size,
                maximum_sequence_length,
            ),
            fill_value=word_padding_id,
            dtype=torch.long,
        )

        character_ids = torch.full(
            (
                batch_size,
                maximum_sequence_length,
                maximum_character_length,
            ),
            fill_value=character_padding_id,
            dtype=torch.long,
        )

        label_ids = torch.full(
            (
                batch_size,
                maximum_sequence_length,
            ),
            fill_value=outside_label_id,
            dtype=torch.long,
        )

        mask = torch.zeros(
            (
                batch_size,
                maximum_sequence_length,
            ),
            dtype=torch.bool,
        )

        lengths = torch.zeros(
            batch_size,
            dtype=torch.long,
        )

        record_ids: list[str] = []

        for batch_index, item in enumerate(
            batch,
        ):
            sequence_length = len(
                item.word_ids,
            )

            lengths[
                batch_index
            ] = sequence_length

            record_ids.append(
                item.record_id,
            )

            word_ids[
                batch_index,
                :sequence_length,
            ] = torch.tensor(
                item.word_ids,
                dtype=torch.long,
            )

            label_ids[
                batch_index,
                :sequence_length,
            ] = torch.tensor(
                item.label_ids,
                dtype=torch.long,
            )

            mask[
                batch_index,
                :sequence_length,
            ] = True

            for token_index, token_characters in enumerate(
                item.character_ids
            ):
                if not token_characters:
                    continue

                character_ids[
                    batch_index,
                    token_index,
                    : len(token_characters),
                ] = torch.tensor(
                    token_characters,
                    dtype=torch.long,
                )

        return {
            "record_ids": record_ids,
            "word_ids": word_ids,
            "character_ids": character_ids,
            "label_ids": label_ids,
            "mask": mask,
            "lengths": lengths,
        }

    return collate


