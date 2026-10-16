"""Training-only vocabularies for the Mask-Vault contextual PII model."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

PAD_CHARACTER = "<PAD>"
UNK_CHARACTER = "<UNK>"


class VocabularyArtifact(BaseModel):
    """Serializable vocabularies created strictly from training data."""

    schema_version: str = "1.0"

    token_to_id: dict[str, int]
    character_to_id: dict[str, int]

    minimum_token_frequency: int = Field(
        ge=1,
    )

    training_token_count: int = Field(
        ge=0,
    )

    unique_training_token_count: int = Field(
        ge=0,
    )


def build_vocabulary(
    records: list[ContextualPiiSequence],
    *,
    minimum_token_frequency: int = 2,
) -> VocabularyArtifact:
    """Build token and character vocabularies from training records only."""

    if minimum_token_frequency < 1:
        raise ValueError(
            "minimum_token_frequency must be at least 1.",
        )

    if not records:
        raise ValueError(
            "Cannot build a vocabulary from an empty dataset.",
        )

    non_training = [
        record.record_id
        for record in records
        if record.split != "train"
    ]

    if non_training:
        raise ValueError(
            "Vocabulary construction received non-training records.",
        )

    token_counts: Counter[str] = Counter()
    characters: set[str] = set()

    for record in records:
        token_counts.update(
            record.tokens,
        )

        for token in record.tokens:
            characters.update(
                token,
            )

    retained_tokens = sorted(
        token
        for token, frequency in token_counts.items()
        if frequency >= minimum_token_frequency
    )

    token_to_id = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1,
    }

    for token in retained_tokens:
        if token not in token_to_id:
            token_to_id[token] = len(
                token_to_id,
            )

    character_to_id = {
        PAD_CHARACTER: 0,
        UNK_CHARACTER: 1,
    }

    for character in sorted(
        characters,
    ):
        if character not in character_to_id:
            character_to_id[
                character
            ] = len(
                character_to_id,
            )

    return VocabularyArtifact(
        token_to_id=token_to_id,
        character_to_id=character_to_id,
        minimum_token_frequency=minimum_token_frequency,
        training_token_count=sum(
            token_counts.values(),
        ),
        unique_training_token_count=len(
            token_counts,
        ),
    )


def save_vocabulary(
    path: Path,
    vocabulary: VocabularyArtifact,
) -> None:
    """Persist a reproducible model vocabulary."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        vocabulary.model_dump_json(
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def load_vocabulary(
    path: Path,
) -> VocabularyArtifact:
    """Load a persisted vocabulary artifact."""

    return VocabularyArtifact.model_validate_json(
        path.read_text(
            encoding="utf-8",
        )
    )


def vocabulary_statistics(
    vocabulary: VocabularyArtifact,
) -> dict[str, int]:
    """Return safe vocabulary statistics."""

    return {
        "token_vocabulary_size": len(
            vocabulary.token_to_id,
        ),
        "character_vocabulary_size": len(
            vocabulary.character_to_id,
        ),
        "training_token_count": (
            vocabulary.training_token_count
        ),
        "unique_training_token_count": (
            vocabulary.unique_training_token_count
        ),
    }


def write_statistics(
    path: Path,
    statistics: dict[str, int],
) -> None:
    """Persist non-sensitive vocabulary statistics."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            statistics,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
