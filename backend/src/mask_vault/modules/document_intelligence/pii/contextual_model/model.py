"""Neural encoder for the Mask-Vault contextual PII V1 model."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from pydantic import BaseModel, Field
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)

from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    MODEL_LABELS,
)


class ContextualPiiEncoderConfig(BaseModel):
    """Configuration for the contextual PII neural encoder."""

    token_vocabulary_size: int = Field(
        ge=2,
    )

    character_vocabulary_size: int = Field(
        ge=2,
    )

    label_count: int = Field(
        default=len(MODEL_LABELS),
        ge=1,
    )

    token_padding_id: int = Field(
        ge=0,
    )

    token_unknown_id: int = Field(
        ge=0,
    )

    character_padding_id: int = Field(
        ge=0,
    )

    word_embedding_dim: int = Field(
        default=128,
        ge=1,
    )

    character_embedding_dim: int = Field(
        default=32,
        ge=1,
    )

    character_channels: int = Field(
        default=64,
        ge=1,
    )

    character_kernel_size: int = Field(
        default=3,
        ge=1,
    )

    lstm_hidden_size: int = Field(
        default=128,
        ge=1,
    )

    dropout: float = Field(
        default=0.30,
        ge=0.0,
        lt=1.0,
    )

    word_dropout: float = Field(
        default=0.05,
        ge=0.0,
        lt=1.0,
    )


class ContextualPiiEncoder(nn.Module):
    """Word + character CNN + BiLSTM contextual sequence encoder."""

    def __init__(
        self,
        config: ContextualPiiEncoderConfig,
    ) -> None:
        super().__init__()

        if config.label_count != len(
            MODEL_LABELS,
        ):
            raise ValueError(
                "The encoder label count must match "
                "the frozen V1 model label space.",
            )

        if (
            config.token_padding_id
            >= config.token_vocabulary_size
        ):
            raise ValueError(
                "Token padding ID is outside the vocabulary.",
            )

        if (
            config.token_unknown_id
            >= config.token_vocabulary_size
        ):
            raise ValueError(
                "Token unknown ID is outside the vocabulary.",
            )

        if (
            config.character_padding_id
            >= config.character_vocabulary_size
        ):
            raise ValueError(
                "Character padding ID is outside the vocabulary.",
            )

        self.config = config

        self.word_embedding = nn.Embedding(
            num_embeddings=(
                config.token_vocabulary_size
            ),
            embedding_dim=(
                config.word_embedding_dim
            ),
            padding_idx=(
                config.token_padding_id
            ),
        )

        self.character_embedding = nn.Embedding(
            num_embeddings=(
                config.character_vocabulary_size
            ),
            embedding_dim=(
                config.character_embedding_dim
            ),
            padding_idx=(
                config.character_padding_id
            ),
        )

        self.character_convolution = nn.Conv1d(
            in_channels=(
                config.character_embedding_dim
            ),
            out_channels=(
                config.character_channels
            ),
            kernel_size=(
                config.character_kernel_size
            ),
        )

        combined_size = (
            config.word_embedding_dim
            + config.character_channels
        )

        self.input_dropout = nn.Dropout(
            config.dropout,
        )

        self.encoder = nn.LSTM(
            input_size=combined_size,
            hidden_size=(
                config.lstm_hidden_size
            ),
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        self.output_dropout = nn.Dropout(
            config.dropout,
        )

        self.emission_layer = nn.Linear(
            config.lstm_hidden_size * 2,
            config.label_count,
        )

    def forward(
        self,
        *,
        word_ids: torch.Tensor,
        character_ids: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return BIO label emission scores for each real token."""

        self._validate_inputs(
            word_ids=word_ids,
            character_ids=character_ids,
            lengths=lengths,
            mask=mask,
        )

        effective_word_ids = (
            self._apply_word_dropout(
                word_ids,
                mask,
            )
        )

        word_features = self.word_embedding(
            effective_word_ids,
        )

        character_features = (
            self._encode_characters(
                character_ids,
            )
        )

        features = torch.cat(
            [
                word_features,
                character_features,
            ],
            dim=-1,
        )

        features = self.input_dropout(
            features,
        )

        packed = pack_padded_sequence(
            features,
            lengths.detach().to(
                device="cpu",
            ),
            batch_first=True,
            enforce_sorted=False,
        )

        packed_output, _ = self.encoder(
            packed,
        )

        encoded, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=word_ids.shape[1],
        )

        encoded = self.output_dropout(
            encoded,
        )

        emissions = self.emission_layer(
            encoded,
        )

        masked_emissions: torch.Tensor = emissions.masked_fill(
            ~mask.unsqueeze(
                -1,
            ),
            0.0,
        )

        return masked_emissions

    def _encode_characters(
        self,
        character_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = character_ids.shape[0]
        sequence_length = character_ids.shape[1]
        character_length = character_ids.shape[2]

        embedded = self.character_embedding(
            character_ids,
        )

        flattened = embedded.reshape(
            batch_size * sequence_length,
            character_length,
            self.config.character_embedding_dim,
        )

        flattened = flattened.transpose(
            1,
            2,
        )

        if (
            character_length
            < self.config.character_kernel_size
        ):
            flattened = functional.pad(
                flattened,
                (
                    0,
                    self.config.character_kernel_size
                    - character_length,
                ),
            )

        convolved = self.character_convolution(
            flattened,
        )

        activated = functional.relu(
            convolved,
        )

        pooled = torch.amax(
            activated,
            dim=-1,
        )

        return pooled.reshape(
            batch_size,
            sequence_length,
            self.config.character_channels,
        )

    def _apply_word_dropout(
        self,
        word_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not self.training
            or self.config.word_dropout == 0.0
        ):
            return word_ids

        candidates = (
            mask
            & (
                word_ids
                != self.config.token_padding_id
            )
            & (
                word_ids
                != self.config.token_unknown_id
            )
        )

        random_values = torch.rand(
            word_ids.shape,
            device=word_ids.device,
        )

        replace = (
            candidates
            & (
                random_values
                < self.config.word_dropout
            )
        )

        dropped_word_ids = word_ids.clone()

        dropped_word_ids[
            replace
        ] = self.config.token_unknown_id

        return dropped_word_ids

    @staticmethod
    def _validate_inputs(
        *,
        word_ids: torch.Tensor,
        character_ids: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        if word_ids.ndim != 2:
            raise ValueError(
                "word_ids must have shape "
                "[batch, sequence].",
            )

        if character_ids.ndim != 3:
            raise ValueError(
                "character_ids must have shape "
                "[batch, sequence, characters].",
            )

        if mask.shape != word_ids.shape:
            raise ValueError(
                "mask shape must match word_ids.",
            )

        if (
            character_ids.shape[:2]
            != word_ids.shape
        ):
            raise ValueError(
                "character_ids batch and sequence "
                "dimensions must match word_ids.",
            )

        if lengths.ndim != 1:
            raise ValueError(
                "lengths must have shape [batch].",
            )

        if lengths.shape[0] != word_ids.shape[0]:
            raise ValueError(
                "length count must match batch size.",
            )

        if bool(
            torch.any(
                lengths <= 0,
            ).item()
        ):
            raise ValueError(
                "All contextual PII sequences "
                "must contain at least one token.",
            )

        if int(
            lengths.max().item()
        ) > word_ids.shape[1]:
            raise ValueError(
                "A sequence length exceeds "
                "the padded sequence width.",
            )

        mask_lengths = mask.sum(
            dim=1,
        ).to(
            device=lengths.device,
            dtype=lengths.dtype,
        )

        if not torch.equal(
            mask_lengths,
            lengths,
        ):
            raise ValueError(
                "Mask token counts must match lengths.",
            )