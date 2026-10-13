"""Tests for the English WikiANN contextual PII adapter."""

import pytest

from mask_vault.modules.document_intelligence.pii.contextual_model.adapters.wikiann import (
    convert_record,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiTag,
)

_LABEL_NAMES = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
]


def test_maps_wikiann_entities_to_mask_vault_labels() -> None:
    result = convert_record(
        index=17,
        split="train",
        tokens=[
            "Meera",
            "Krishnan",
            "joined",
            "Northbridge",
            "Bank",
            "in",
            "London",
        ],
        ner_tags=[
            1,
            2,
            0,
            3,
            4,
            0,
            5,
        ],
        label_names=_LABEL_NAMES,
    )

    assert result.labels == [
        ContextualPiiTag.B_PERSON_NAME,
        ContextualPiiTag.I_PERSON_NAME,
        ContextualPiiTag.OUTSIDE,
        ContextualPiiTag.B_ORGANIZATION,
        ContextualPiiTag.I_ORGANIZATION,
        ContextualPiiTag.OUTSIDE,
        ContextualPiiTag.B_LOCATION,
    ]


def test_preserves_official_split() -> None:
    result = convert_record(
        index=4,
        split="validation",
        tokens=[
            "London",
        ],
        ner_tags=[
            5,
        ],
        label_names=_LABEL_NAMES,
    )

    assert result.split == "validation"
    assert result.record_id == "wikiann-en-validation-4"
    assert result.source_document_id == "validation-4"


def test_rejects_invalid_tag_identifier() -> None:
    with pytest.raises(
        ValueError,
        match="outside the label vocabulary",
    ):
        convert_record(
            index=1,
            split="test",
            tokens=[
                "Example",
            ],
            ner_tags=[
                99,
            ],
            label_names=_LABEL_NAMES,
        )


def test_rejects_whitespace_only_tokens() -> None:
    with pytest.raises(
        ValueError,
        match="whitespace-only",
    ):
        convert_record(
            index=1,
            split="train",
            tokens=[
                "London",
                " ",
            ],
            ner_tags=[
                5,
                0,
            ],
            label_names=_LABEL_NAMES,
        )
