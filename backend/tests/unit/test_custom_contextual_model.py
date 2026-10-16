"""Tests for Mask-Vault custom contextual-model inference."""

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiTag,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    LABEL_TO_ID,
)
from mask_vault.modules.document_intelligence.pii.custom_contextual_model import (
    _entities_from_labels,
    _tokenize,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectorSource,
    EntityType,
)


def _label(
    tag: ContextualPiiTag,
) -> int:
    return LABEL_TO_ID[
        tag
    ]


def test_tokenizer_preserves_character_offsets() -> None:
    text = (
        "Alex Morgan joined Northbridge Bank "
        "in London."
    )

    tokens = _tokenize(
        text
    )

    assert [
        token.text
        for token in tokens
    ] == [
        "Alex",
        "Morgan",
        "joined",
        "Northbridge",
        "Bank",
        "in",
        "London",
        ".",
    ]

    for token in tokens:
        assert (
            text[
                token.start:
                token.end
            ]
            == token.text
        )


def test_bio_predictions_reconstruct_entity_ranges() -> None:
    text = (
        "Alex Morgan joined Northbridge Bank "
        "in London."
    )

    tokens = _tokenize(
        text
    )

    labels = [
        _label(
            ContextualPiiTag.B_PERSON_NAME
        ),
        _label(
            ContextualPiiTag.I_PERSON_NAME
        ),
        _label(
            ContextualPiiTag.OUTSIDE
        ),
        _label(
            ContextualPiiTag.B_ORGANIZATION
        ),
        _label(
            ContextualPiiTag.I_ORGANIZATION
        ),
        _label(
            ContextualPiiTag.OUTSIDE
        ),
        _label(
            ContextualPiiTag.B_LOCATION
        ),
        _label(
            ContextualPiiTag.OUTSIDE
        ),
    ]

    entities = _entities_from_labels(
        tokens=tokens,
        label_ids=labels,
    )

    assert [
        (
            entity.entity_type,
            text[
                entity.start:
                entity.end
            ],
        )
        for entity in entities
    ] == [
        (
            EntityType.PERSON_NAME,
            "Alex Morgan",
        ),
        (
            EntityType.ORGANIZATION,
            "Northbridge Bank",
        ),
        (
            EntityType.LOCATION,
            "London",
        ),
    ]


def test_unexpected_inside_tag_recovers_as_entity_start() -> None:
    text = "London office"

    tokens = _tokenize(
        text
    )

    entities = _entities_from_labels(
        tokens=tokens,
        label_ids=[
            _label(
                ContextualPiiTag.I_LOCATION
            ),
            _label(
                ContextualPiiTag.OUTSIDE
            ),
        ],
    )

    assert len(
        entities
    ) == 1

    assert (
        entities[
            0
        ].entity_type
        == EntityType.LOCATION
    )

    assert (
        text[
            entities[0].start:
            entities[0].end
        ]
        == "London"
    )


def test_custom_detector_has_distinct_evidence_source() -> None:
    assert (
        DetectorSource.CUSTOM_CONTEXTUAL_MODEL.value
        == "custom_contextual_model"
    )