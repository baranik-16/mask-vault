"""Tests for the Kaggle contextual PII dataset adapter."""

from mask_vault.modules.document_intelligence.pii.contextual_model.adapters.kaggle_pii import (
    KagglePiiDocument,
    assign_split,
    convert_document,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiTag,
)


def _source_document() -> KagglePiiDocument:
    return KagglePiiDocument(
        document=42,
        full_text=(
            "Meera Krishnan lives at 12 Lake Road. "
            "Email meera@example.test"
        ),
        tokens=[
            "Meera",
            "Krishnan",
            "lives",
            "at",
            "12",
            "Lake",
            "Road",
            ".",
            "Email",
            "meera@example.test",
        ],
        trailing_whitespace=[
            True,
            True,
            True,
            True,
            True,
            True,
            False,
            True,
            True,
            False,
        ],
        labels=[
            "B-NAME_STUDENT",
            "I-NAME_STUDENT",
            "O",
            "O",
            "B-STREET_ADDRESS",
            "I-STREET_ADDRESS",
            "I-STREET_ADDRESS",
            "O",
            "O",
            "B-EMAIL",
        ],
    )


def test_maps_contextual_labels_and_excludes_structured_pii() -> None:
    result = convert_document(
        _source_document(),
        seed="test-seed",
    )

    assert result.labels == [
        ContextualPiiTag.B_PERSON_NAME,
        ContextualPiiTag.I_PERSON_NAME,
        ContextualPiiTag.OUTSIDE,
        ContextualPiiTag.OUTSIDE,
        ContextualPiiTag.B_ADDRESS,
        ContextualPiiTag.I_ADDRESS,
        ContextualPiiTag.I_ADDRESS,
        ContextualPiiTag.OUTSIDE,
        ContextualPiiTag.OUTSIDE,
        ContextualPiiTag.OUTSIDE,
    ]


def test_preserves_source_document_identity() -> None:
    result = convert_document(
        _source_document(),
        seed="test-seed",
    )

    assert result.record_id == "kaggle-pii-42"
    assert result.source_document_id == "42"
    assert result.source_dataset == "kaggle-pii-educational-data"


def test_split_assignment_is_reproducible() -> None:
    first = assign_split(
        "123",
        seed="mask-vault-test",
    )

    second = assign_split(
        "123",
        seed="mask-vault-test",
    )

    assert first == second
    assert first in {
        "train",
        "validation",
        "test",
    }


def test_different_documents_can_be_split_independently() -> None:
    results = {
        assign_split(
            str(document_id),
            seed="mask-vault-test",
        )
        for document_id in range(200)
    }

    assert results == {
        "train",
        "validation",
        "test",
    }

def test_removes_whitespace_inside_address_annotation() -> None:
    document = KagglePiiDocument(
        document=99,
        full_text="12\nLake Road",
        tokens=[
            "12",
            "\n",
            "Lake",
            "Road",
        ],
        trailing_whitespace=[
            False,
            False,
            True,
            False,
        ],
        labels=[
            "B-STREET_ADDRESS",
            "I-STREET_ADDRESS",
            "I-STREET_ADDRESS",
            "I-STREET_ADDRESS",
        ],
    )

    result = convert_document(
        document,
        seed="test-seed",
    )

    assert result.tokens == [
        "12",
        "Lake",
        "Road",
    ]

    assert result.labels == [
        ContextualPiiTag.B_ADDRESS,
        ContextualPiiTag.I_ADDRESS,
        ContextualPiiTag.I_ADDRESS,
    ]
