"""Tests for the contextual PII training dataset contract."""

from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
    load_dataset_jsonl,
    validate_dataset,
    write_dataset_jsonl,
)


def _record(
    *,
    record_id: str = "record-1",
    source_document_id: str = "document-1",
    split: Literal[
        "train",
        "validation",
        "test",
    ] = "train",
) -> ContextualPiiSequence:
    return ContextualPiiSequence(
        record_id=record_id,
        source_dataset="example-source",
        source_document_id=source_document_id,
        split=split,
        tokens=[
            "Employee",
            "Meera",
            "Krishnan",
            "London",
        ],
        labels=[
            ContextualPiiTag.OUTSIDE,
            ContextualPiiTag.B_PERSON_NAME,
            ContextualPiiTag.I_PERSON_NAME,
            ContextualPiiTag.B_LOCATION,
        ],
    )


def test_valid_dataset_produces_summary() -> None:
    report = validate_dataset(
        [
            _record(),
        ]
    )

    assert report.record_count == 1
    assert report.token_count == 4
    assert report.entity_token_count == 3
    assert report.split_record_counts == {
        "train": 1,
    }

    assert report.label_counts[
        "B-PERSON_NAME"
    ] == 1

    assert report.label_counts[
        "I-PERSON_NAME"
    ] == 1

    assert report.label_counts[
        "B-LOCATION"
    ] == 1


def test_rejects_misaligned_tokens_and_labels() -> None:
    with pytest.raises(
        ValidationError,
    ):
        ContextualPiiSequence(
            record_id="record-1",
            source_dataset="example-source",
            source_document_id="document-1",
            split="train",
            tokens=[
                "Meera",
                "Krishnan",
            ],
            labels=[
                ContextualPiiTag.B_PERSON_NAME,
            ],
        )


def test_rejects_invalid_bio_transition() -> None:
    with pytest.raises(
        ValidationError,
    ):
        ContextualPiiSequence(
            record_id="record-1",
            source_dataset="example-source",
            source_document_id="document-1",
            split="train",
            tokens=[
                "Meera",
                "Krishnan",
            ],
            labels=[
                ContextualPiiTag.I_PERSON_NAME,
                ContextualPiiTag.I_PERSON_NAME,
            ],
        )


def test_rejects_source_document_split_leakage() -> None:
    records = [
        _record(
            record_id="train-record",
            source_document_id="same-document",
            split="train",
        ),
        _record(
            record_id="validation-record",
            source_document_id="same-document",
            split="validation",
        ),
    ]

    with pytest.raises(
        ValueError,
        match="multiple dataset splits",
    ):
        validate_dataset(
            records,
        )


def test_jsonl_round_trip(
    tmp_path: Path,
) -> None:
    destination = (
        tmp_path /
        "contextual-pii.jsonl"
    )

    expected = [
        _record(),
        _record(
            record_id="record-2",
            source_document_id="document-2",
            split="validation",
        ),
    ]

    write_dataset_jsonl(
        destination,
        expected,
    )

    actual = load_dataset_jsonl(
        destination,
    )

    assert actual == expected


