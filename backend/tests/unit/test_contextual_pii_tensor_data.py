"""Tests for contextual PII PyTorch tensor preparation."""

import torch

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    label_to_id,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.tensor_data import (
    ContextualPiiTensorDataset,
    make_collate_fn,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    PAD_CHARACTER,
    PAD_TOKEN,
    UNK_CHARACTER,
    UNK_TOKEN,
    VocabularyArtifact,
)


def _vocabulary() -> VocabularyArtifact:
    return VocabularyArtifact(
        token_to_id={
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
            "Meera": 2,
            "London": 3,
        },
        character_to_id={
            PAD_CHARACTER: 0,
            UNK_CHARACTER: 1,
            "M": 2,
            "e": 3,
            "r": 4,
            "a": 5,
            "L": 6,
            "o": 7,
            "n": 8,
            "d": 9,
        },
        minimum_token_frequency=1,
        training_token_count=2,
        unique_training_token_count=2,
    )


def _record(
    *,
    record_id: str,
    tokens: list[str],
    labels: list[ContextualPiiTag],
) -> ContextualPiiSequence:
    return ContextualPiiSequence(
        record_id=record_id,
        source_dataset="test-source",
        source_document_id=record_id,
        split="train",
        tokens=tokens,
        labels=labels,
    )


def test_encodes_known_and_unknown_tokens() -> None:
    dataset = ContextualPiiTensorDataset(
        [
            _record(
                record_id="one",
                tokens=[
                    "Meera",
                    "Coventry",
                ],
                labels=[
                    ContextualPiiTag.B_PERSON_NAME,
                    ContextualPiiTag.B_LOCATION,
                ],
            )
        ],
        _vocabulary(),
    )

    encoded = dataset[
        0
    ]

    assert encoded.word_ids == [
        2,
        1,
    ]

    assert encoded.label_ids == [
        label_to_id(
            ContextualPiiTag.B_PERSON_NAME,
        ),
        label_to_id(
            ContextualPiiTag.B_LOCATION,
        ),
    ]


def test_encodes_unknown_characters() -> None:
    dataset = ContextualPiiTensorDataset(
        [
            _record(
                record_id="one",
                tokens=[
                    "Mx",
                ],
                labels=[
                    ContextualPiiTag.B_PERSON_NAME,
                ],
            )
        ],
        _vocabulary(),
    )

    encoded = dataset[
        0
    ]

    assert encoded.character_ids[
        0
    ] == [
        2,
        1,
    ]


def test_truncates_long_character_sequences() -> None:
    dataset = ContextualPiiTensorDataset(
        [
            _record(
                record_id="one",
                tokens=[
                    "Meera",
                ],
                labels=[
                    ContextualPiiTag.B_PERSON_NAME,
                ],
            )
        ],
        _vocabulary(),
        max_characters_per_token=3,
    )

    encoded = dataset[
        0
    ]

    assert len(
        encoded.character_ids[
            0
        ]
    ) == 3


def test_collate_pads_sequences_and_builds_mask() -> None:
    vocabulary = _vocabulary()

    dataset = ContextualPiiTensorDataset(
        [
            _record(
                record_id="long",
                tokens=[
                    "Meera",
                    "London",
                ],
                labels=[
                    ContextualPiiTag.B_PERSON_NAME,
                    ContextualPiiTag.B_LOCATION,
                ],
            ),
            _record(
                record_id="short",
                tokens=[
                    "London",
                ],
                labels=[
                    ContextualPiiTag.B_LOCATION,
                ],
            ),
        ],
        vocabulary,
    )

    collate = make_collate_fn(
        vocabulary,
    )

    batch = collate(
        [
            dataset[0],
            dataset[1],
        ]
    )

    assert batch[
        "word_ids"
    ].shape == (
        2,
        2,
    )

    assert batch[
        "character_ids"
    ].shape[
        :2
    ] == (
        2,
        2,
    )

    assert batch[
        "label_ids"
    ].shape == (
        2,
        2,
    )

    assert torch.equal(
        batch[
            "mask"
        ],
        torch.tensor(
            [
                [
                    True,
                    True,
                ],
                [
                    True,
                    False,
                ],
            ],
            dtype=torch.bool,
        ),
    )

    assert torch.equal(
        batch[
            "lengths"
        ],
        torch.tensor(
            [
                2,
                1,
            ],
            dtype=torch.long,
        ),
    )

    assert batch[
        "word_ids"
    ][
        1,
        1,
    ].item() == vocabulary.token_to_id[
        PAD_TOKEN
    ]


def test_rejects_invalid_character_limit() -> None:
    try:
        ContextualPiiTensorDataset(
            [],
            _vocabulary(),
            max_characters_per_token=0,
        )
    except ValueError as exc:
        assert "at least 1" in str(
            exc
        )
    else:
        raise AssertionError(
            "Expected invalid character limit to fail.",
        )
