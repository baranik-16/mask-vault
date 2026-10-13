"""Tests for the clean contextual PII V1 corpus builder."""

from mask_vault.modules.document_intelligence.pii.contextual_model.corpus import (
    chunk_record,
    project_v1_record,
    remove_cross_split_duplicates,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
    DatasetSplit,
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


def test_v1_projection_removes_address_labels() -> None:
    record = _record(
        record_id="one",
        tokens=[
            "12",
            "Lake",
            "Road",
            "London",
        ],
        labels=[
            ContextualPiiTag.B_ADDRESS,
            ContextualPiiTag.I_ADDRESS,
            ContextualPiiTag.I_ADDRESS,
            ContextualPiiTag.B_LOCATION,
        ],
    )

    projected = project_v1_record(
        record,
    )

    assert projected.labels == [
        ContextualPiiTag.OUTSIDE,
        ContextualPiiTag.OUTSIDE,
        ContextualPiiTag.OUTSIDE,
        ContextualPiiTag.B_LOCATION,
    ]


def test_chunking_does_not_split_entity() -> None:
    record = _record(
        record_id="one",
        tokens=[
            "a",
            "b",
            "Northbridge",
            "International",
            "Bank",
            "c",
        ],
        labels=[
            ContextualPiiTag.OUTSIDE,
            ContextualPiiTag.OUTSIDE,
            ContextualPiiTag.B_ORGANIZATION,
            ContextualPiiTag.I_ORGANIZATION,
            ContextualPiiTag.I_ORGANIZATION,
            ContextualPiiTag.OUTSIDE,
        ],
    )

    chunks = chunk_record(
        record,
        max_tokens=4,
    )

    assert chunks[0].tokens == [
        "a",
        "b",
    ]

    assert chunks[1].tokens == [
        "Northbridge",
        "International",
        "Bank",
        "c",
    ]


def test_chunking_preserves_source_document_identity() -> None:
    record = _record(
        record_id="one",
        tokens=[
            "a",
            "b",
            "c",
        ],
        labels=[
            ContextualPiiTag.OUTSIDE,
            ContextualPiiTag.OUTSIDE,
            ContextualPiiTag.OUTSIDE,
        ],
    )

    chunks = chunk_record(
        record,
        max_tokens=2,
    )

    assert len(chunks) == 2

    assert all(
        chunk.source_document_id
        == record.source_document_id
        for chunk in chunks
    )


def test_removes_exact_sequence_present_across_splits() -> None:
    train = _record(
        record_id="train-one",
        split="train",
        tokens=[
            "Same",
            "sequence",
        ],
        labels=[
            ContextualPiiTag.OUTSIDE,
            ContextualPiiTag.OUTSIDE,
        ],
    )

    test = _record(
        record_id="test-one",
        split="test",
        tokens=[
            "Same",
            "sequence",
        ],
        labels=[
            ContextualPiiTag.OUTSIDE,
            ContextualPiiTag.OUTSIDE,
        ],
    )

    unique = _record(
        record_id="unique",
        split="validation",
        tokens=[
            "Different",
            "sequence",
        ],
        labels=[
            ContextualPiiTag.OUTSIDE,
            ContextualPiiTag.OUTSIDE,
        ],
    )

    cleaned, duplicate_count, removed_count = (
        remove_cross_split_duplicates(
            [
                train,
                test,
                unique,
            ]
        )
    )

    assert duplicate_count == 1
    assert removed_count == 2
    assert cleaned == [
        unique,
    ]
