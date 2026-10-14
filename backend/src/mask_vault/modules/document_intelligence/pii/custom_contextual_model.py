"""Local inference adapter for the Mask-Vault contextual PII model."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from mask_vault.core.exceptions import AppError
from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    id_to_label,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.model import (
    ContextualPiiEncoderConfig,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.sequence_model import (
    ContextualPiiModel,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    PAD_CHARACTER,
    UNK_CHARACTER,
    UNK_TOKEN,
    VocabularyArtifact,
    load_vocabulary,
)
from mask_vault.modules.document_intelligence.pii.ner_reconciliation import (
    reconcile_contextual_ner_candidates,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)

_TOKEN_PATTERN = re.compile(
    r"\w+|[^\w\s]",
    re.UNICODE,
)

_MODEL_ENTITY_MAP = {
    "PERSON_NAME": EntityType.PERSON_NAME,
    "ORGANIZATION": EntityType.ORGANIZATION,
    "LOCATION": EntityType.LOCATION,
}


@dataclass(frozen=True, slots=True)
class _TokenSpan:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class _PredictedEntity:
    entity_type: EntityType
    start: int
    end: int


@dataclass(frozen=True)
class _Runtime:
    model: ContextualPiiModel
    vocabulary: VocabularyArtifact


def _tokenize(
    text: str,
) -> list[_TokenSpan]:
    """Tokenize page text while preserving exact character offsets."""

    return [
        _TokenSpan(
            text=match.group(
                0
            ),
            start=match.start(),
            end=match.end(),
        )
        for match in _TOKEN_PATTERN.finditer(
            text
        )
    ]


def _entities_from_labels(
    *,
    tokens: list[_TokenSpan],
    label_ids: list[int],
) -> list[_PredictedEntity]:
    """Convert BIO predictions into page-relative entity ranges."""

    if len(tokens) != len(
        label_ids
    ):
        raise ValueError(
            "Token and label counts must match."
        )

    entities: list[
        _PredictedEntity
    ] = []

    current_type: EntityType | None = None
    current_start: int | None = None
    current_end: int | None = None

    def close_entity() -> None:
        nonlocal current_type
        nonlocal current_start
        nonlocal current_end

        if (
            current_type is not None
            and current_start is not None
            and current_end is not None
        ):
            entities.append(
                _PredictedEntity(
                    entity_type=current_type,
                    start=current_start,
                    end=current_end,
                )
            )

        current_type = None
        current_start = None
        current_end = None

    for token, label_id in zip(
        tokens,
        label_ids,
        strict=True,
    ):
        label = id_to_label(
            label_id
        ).value

        if label == "O":
            close_entity()
            continue

        prefix, raw_entity_type = label.split(
            "-",
            maxsplit=1,
        )

        entity_type = _MODEL_ENTITY_MAP.get(
            raw_entity_type
        )

        if entity_type is None:
            close_entity()
            continue

        if prefix == "B":
            close_entity()

            current_type = entity_type
            current_start = token.start
            current_end = token.end
            continue

        if prefix != "I":
            close_entity()
            continue

        if (
            current_type is None
            or current_type != entity_type
        ):
            close_entity()

            current_type = entity_type
            current_start = token.start
            current_end = token.end
            continue

        current_end = token.end

    close_entity()

    return entities


class CustomContextualPiiDetector:
    """Run the trained Mask-Vault contextual model on reconstructed page text."""

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        vocabulary_path: Path,
        evidence_score: float,
        max_tokens_per_sequence: int = 128,
        max_characters_per_token: int = 32,
    ) -> None:
        if not 0.0 <= evidence_score <= 1.0:
            raise ValueError(
                "evidence_score must be between 0 and 1."
            )

        if max_tokens_per_sequence < 1:
            raise ValueError(
                "max_tokens_per_sequence must be at least 1."
            )

        if max_characters_per_token < 1:
            raise ValueError(
                "max_characters_per_token must be at least 1."
            )

        self._checkpoint_path = checkpoint_path
        self._vocabulary_path = vocabulary_path
        self._evidence_score = evidence_score
        self._max_tokens_per_sequence = (
            max_tokens_per_sequence
        )
        self._max_characters_per_token = (
            max_characters_per_token
        )

        self._runtime: _Runtime | None = None

    def detect(
        self,
        page: PageTextIndex,
    ) -> list[DetectionCandidate]:
        """Return coordinate-aware custom-model entities for one page."""

        if not page.text:
            return []

        tokens = _tokenize(
            page.text
        )

        if not tokens:
            return []

        try:
            runtime = self._get_runtime()

            output: list[
                DetectionCandidate
            ] = []

            for chunk_start in range(
                0,
                len(tokens),
                self._max_tokens_per_sequence,
            ):
                chunk = tokens[
                    chunk_start:
                    chunk_start
                    + self._max_tokens_per_sequence
                ]

                label_ids = self._predict_chunk(
                    runtime=runtime,
                    tokens=chunk,
                )

                entities = _entities_from_labels(
                    tokens=chunk,
                    label_ids=label_ids,
                )

                for entity in entities:
                    bbox = page.bbox_for_range(
                        entity.start,
                        entity.end,
                    )

                    if bbox is None:
                        continue

                    output.append(
                        DetectionCandidate(
                            entity_type=entity.entity_type,
                            page_number=page.page_number,
                            text=page.text[
                                entity.start:
                                entity.end
                            ],
                            start=entity.start,
                            end=entity.end,
                            bbox=bbox,
                            confidence=self._evidence_score,
                            sources=[
                                DetectorSource.CUSTOM_CONTEXTUAL_MODEL
                            ],
                        )
                    )

            return reconcile_contextual_ner_candidates(
                page,
                output,
            )

        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                code="custom_contextual_model_inference_failed",
                message=(
                    "The local Mask-Vault contextual PII model "
                    "could not process a document page."
                ),
                status_code=500,
            ) from exc

    def _get_runtime(
        self,
    ) -> _Runtime:
        if self._runtime is not None:
            return self._runtime

        self._runtime = self._load_runtime()

        return self._runtime

    def _load_runtime(
        self,
    ) -> _Runtime:
        if not self._checkpoint_path.is_file():
            raise AppError(
                code="custom_contextual_model_checkpoint_missing",
                message=(
                    "The configured Mask-Vault contextual PII "
                    "checkpoint is unavailable."
                ),
                status_code=503,
            )

        if not self._vocabulary_path.is_file():
            raise AppError(
                code="custom_contextual_model_vocabulary_missing",
                message=(
                    "The configured Mask-Vault contextual PII "
                    "vocabulary is unavailable."
                ),
                status_code=503,
            )

        try:
            vocabulary = load_vocabulary(
                self._vocabulary_path
            )

            checkpoint: dict[
                str,
                Any,
            ] = torch.load(
                self._checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

            raw_config = checkpoint.get(
                "encoder_config"
            )

            if not isinstance(
                raw_config,
                dict,
            ):
                raise ValueError(
                    "Checkpoint encoder_config is invalid."
                )

            config = (
                ContextualPiiEncoderConfig.model_validate(
                    raw_config
                )
            )

            if (
                config.token_vocabulary_size
                != len(
                    vocabulary.token_to_id
                )
            ):
                raise ValueError(
                    "Checkpoint token vocabulary size "
                    "does not match the vocabulary artifact."
                )

            if (
                config.character_vocabulary_size
                != len(
                    vocabulary.character_to_id
                )
            ):
                raise ValueError(
                    "Checkpoint character vocabulary size "
                    "does not match the vocabulary artifact."
                )

            raw_state = checkpoint.get(
                "model_state_dict"
            )

            if not isinstance(
                raw_state,
                dict,
            ):
                raise ValueError(
                    "Checkpoint model_state_dict is invalid."
                )

            model = ContextualPiiModel(
                config
            )

            model.load_state_dict(
                raw_state
            )

            model.to(
                torch.device(
                    "cpu"
                )
            )

            model.eval()

        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                code="custom_contextual_model_initialization_failed",
                message=(
                    "The configured Mask-Vault contextual PII "
                    "model could not be initialized."
                ),
                status_code=503,
            ) from exc

        return _Runtime(
            model=model,
            vocabulary=vocabulary,
        )

    def _predict_chunk(
        self,
        *,
        runtime: _Runtime,
        tokens: list[_TokenSpan],
    ) -> list[int]:
        vocabulary = runtime.vocabulary

        unknown_word_id = vocabulary.token_to_id[
            UNK_TOKEN
        ]

        unknown_character_id = (
            vocabulary.character_to_id[
                UNK_CHARACTER
            ]
        )

        character_padding_id = (
            vocabulary.character_to_id[
                PAD_CHARACTER
            ]
        )

        word_ids = [
            vocabulary.token_to_id.get(
                token.text,
                unknown_word_id,
            )
            for token in tokens
        ]

        encoded_characters = [
            [
                vocabulary.character_to_id.get(
                    character,
                    unknown_character_id,
                )
                for character in token.text[
                    : self._max_characters_per_token
                ]
            ]
            for token in tokens
        ]

        maximum_character_length = max(
            (
                len(characters)
                for characters in encoded_characters
            ),
            default=1,
        )

        character_ids = torch.full(
            (
                1,
                len(tokens),
                maximum_character_length,
            ),
            fill_value=character_padding_id,
            dtype=torch.long,
        )

        for token_index, characters in enumerate(
            encoded_characters
        ):
            if not characters:
                continue

            character_ids[
                0,
                token_index,
                : len(characters),
            ] = torch.tensor(
                characters,
                dtype=torch.long,
            )

        word_tensor = torch.tensor(
            [
                word_ids
            ],
            dtype=torch.long,
        )

        mask = torch.ones(
            (
                1,
                len(tokens),
            ),
            dtype=torch.bool,
        )

        lengths = torch.tensor(
            [
                len(tokens)
            ],
            dtype=torch.long,
        )

        with torch.inference_mode():
            paths = runtime.model.decode(
                word_ids=word_tensor,
                character_ids=character_ids,
                lengths=lengths,
                mask=mask,
            )

        if len(paths) != 1:
            raise RuntimeError(
                "Custom contextual model returned "
                "an unexpected batch size."
            )

        if len(paths[0]) != len(
            tokens
        ):
            raise RuntimeError(
                "Custom contextual model returned "
                "an unexpected sequence length."
            )

        return paths[0]