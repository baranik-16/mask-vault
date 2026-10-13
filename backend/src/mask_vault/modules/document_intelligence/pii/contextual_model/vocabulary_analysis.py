"""Coverage analysis for contextual PII model vocabularies."""

from __future__ import annotations

from pydantic import BaseModel, Field

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    UNK_CHARACTER,
    UNK_TOKEN,
    VocabularyArtifact,
)


class VocabularyCoverage(BaseModel):
    """Token and character coverage for one dataset split."""

    record_count: int = Field(ge=0)

    token_count: int = Field(ge=0)
    unknown_token_count: int = Field(ge=0)
    unknown_token_rate: float = Field(ge=0.0, le=1.0)

    entity_token_count: int = Field(ge=0)
    unknown_entity_token_count: int = Field(ge=0)
    unknown_entity_token_rate: float = Field(ge=0.0, le=1.0)

    unique_unknown_token_count: int = Field(ge=0)

    character_count: int = Field(ge=0)
    unknown_character_count: int = Field(ge=0)
    unknown_character_rate: float = Field(ge=0.0, le=1.0)


def analyze_vocabulary_coverage(
    records: list[ContextualPiiSequence],
    vocabulary: VocabularyArtifact,
) -> VocabularyCoverage:
    """Measure vocabulary coverage without modifying the dataset."""

    token_count = 0
    unknown_token_count = 0

    entity_token_count = 0
    unknown_entity_token_count = 0

    character_count = 0
    unknown_character_count = 0

    unknown_tokens: set[str] = set()

    token_vocabulary = vocabulary.token_to_id
    character_vocabulary = vocabulary.character_to_id

    if UNK_TOKEN not in token_vocabulary:
        raise ValueError(
            "Token vocabulary is missing the unknown-token entry.",
        )

    if UNK_CHARACTER not in character_vocabulary:
        raise ValueError(
            "Character vocabulary is missing the unknown-character entry.",
        )

    for record in records:
        for token, label in zip(
            record.tokens,
            record.labels,
            strict=True,
        ):
            token_count += 1

            token_unknown = token not in token_vocabulary

            if token_unknown:
                unknown_token_count += 1
                unknown_tokens.add(token)

            if label is not ContextualPiiTag.OUTSIDE:
                entity_token_count += 1

                if token_unknown:
                    unknown_entity_token_count += 1

            for character in token:
                character_count += 1

                if character not in character_vocabulary:
                    unknown_character_count += 1

    return VocabularyCoverage(
        record_count=len(records),
        token_count=token_count,
        unknown_token_count=unknown_token_count,
        unknown_token_rate=_rate(
            unknown_token_count,
            token_count,
        ),
        entity_token_count=entity_token_count,
        unknown_entity_token_count=unknown_entity_token_count,
        unknown_entity_token_rate=_rate(
            unknown_entity_token_count,
            entity_token_count,
        ),
        unique_unknown_token_count=len(
            unknown_tokens,
        ),
        character_count=character_count,
        unknown_character_count=unknown_character_count,
        unknown_character_rate=_rate(
            unknown_character_count,
            character_count,
        ),
    )


def _rate(
    numerator: int,
    denominator: int,
) -> float:
    if denominator == 0:
        return 0.0

    return numerator / denominator
