"""Tests for contextual PII model vocabulary construction."""

import pytest

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
    DatasetSplit,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    PAD_CHARACTER,
    PAD_TOKEN,
    UNK_CHARACTER,
    UNK_TOKEN,
    build_vocabulary,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary_analysis import (
    analyze_vocabulary_coverage,
)


def _record(
    *,
    record_id: str,
    split: DatasetSplit = "train",
    tokens: list[str],
    labels: list[ContextualPiiTag],
) -> ContextualPiiSequence:
    return ContextualPiiSequence(
        record_id=record_id,
        source_dataset="test-source",
        source_document_id=record_id,
        split=split,
        tokens=tokens,
        labels=labels,
    )


def test_builds_vocabulary_from_training_records() -> None:
    records = [
        _record(
            record_id="one",
            tokens=[
                "Meera",
                "London",
                "London",
            ],
            labels=[
                ContextualPiiTag.B_PERSON_NAME,
                ContextualPiiTag.B_LOCATION,
                ContextualPiiTag.B_LOCATION,
            ],
        )
    ]

    vocabulary = build_vocabulary(
        records,
        minimum_token_frequency=2,
    )

    assert vocabulary.token_to_id[
        PAD_TOKEN
    ] == 0

    assert vocabulary.token_to_id[
        UNK_TOKEN
    ] == 1

    assert "London" in vocabulary.token_to_id
    assert "Meera" not in vocabulary.token_to_id


def test_rejects_non_training_records() -> None:
    records = [
        _record(
            record_id="validation-one",
            split="validation",
            tokens=[
                "London",
            ],
            labels=[
                ContextualPiiTag.B_LOCATION,
            ],
        )
    ]

    with pytest.raises(
        ValueError,
        match="non-training",
    ):
        build_vocabulary(
            records,
        )


def test_character_vocabulary_uses_all_training_tokens() -> None:
    records = [
        _record(
            record_id="one",
            tokens=[
                "RareZ",
                "common",
                "common",
            ],
            labels=[
                ContextualPiiTag.OUTSIDE,
                ContextualPiiTag.OUTSIDE,
                ContextualPiiTag.OUTSIDE,
            ],
        )
    ]

    vocabulary = build_vocabulary(
        records,
        minimum_token_frequency=2,
    )

    assert "RareZ" not in vocabulary.token_to_id
    assert "Z" in vocabulary.character_to_id

    assert vocabulary.character_to_id[
        PAD_CHARACTER
    ] == 0

    assert vocabulary.character_to_id[
        UNK_CHARACTER
    ] == 1


def test_vocabulary_ids_are_reproducible() -> None:
    first = build_vocabulary(
        [
            _record(
                record_id="one",
                tokens=[
                    "zebra",
                    "apple",
                ],
                labels=[
                    ContextualPiiTag.OUTSIDE,
                    ContextualPiiTag.OUTSIDE,
                ],
            )
        ],
        minimum_token_frequency=1,
    )

    second = build_vocabulary(
        [
            _record(
                record_id="two",
                tokens=[
                    "apple",
                    "zebra",
                ],
                labels=[
                    ContextualPiiTag.OUTSIDE,
                    ContextualPiiTag.OUTSIDE,
                ],
            )
        ],
        minimum_token_frequency=1,
    )

    assert first.token_to_id == second.token_to_id


def test_reports_validation_oov_rates() -> None:
    training = [
        _record(
            record_id="train-one",
            tokens=[
                "London",
                "Bank",
            ],
            labels=[
                ContextualPiiTag.B_LOCATION,
                ContextualPiiTag.B_ORGANIZATION,
            ],
        )
    ]

    vocabulary = build_vocabulary(
        training,
        minimum_token_frequency=1,
    )

    validation = [
        _record(
            record_id="validation-one",
            split="validation",
            tokens=[
                "London",
                "Coventry",
            ],
            labels=[
                ContextualPiiTag.B_LOCATION,
                ContextualPiiTag.B_LOCATION,
            ],
        )
    ]

    coverage = analyze_vocabulary_coverage(
        validation,
        vocabulary,
    )

    assert coverage.token_count == 2
    assert coverage.unknown_token_count == 1
    assert coverage.unknown_token_rate == 0.5

    assert coverage.entity_token_count == 2
    assert coverage.unknown_entity_token_count == 1
    assert coverage.unknown_entity_token_rate == 0.5
