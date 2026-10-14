"""Complete trainable contextual PII sequence model."""

from __future__ import annotations

import torch
from torch import nn

from mask_vault.modules.document_intelligence.pii.contextual_model.crf import (
    LinearChainCrf,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.model import (
    ContextualPiiEncoder,
    ContextualPiiEncoderConfig,
)


class ContextualPiiModel(nn.Module):
    """Word/character BiLSTM encoder with a BIO-constrained CRF decoder."""

    def __init__(
        self,
        config: ContextualPiiEncoderConfig,
    ) -> None:
        super().__init__()

        self.config = config

        self.encoder = ContextualPiiEncoder(
            config,
        )

        self.crf = LinearChainCrf(
            label_count=config.label_count,
        )

    def forward(
        self,
        *,
        word_ids: torch.Tensor,
        character_ids: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return per-token label emission scores."""

        emissions: torch.Tensor = self.encoder(
            word_ids=word_ids,
            character_ids=character_ids,
            lengths=lengths,
            mask=mask,
        )

        return emissions

    def loss(
        self,
        *,
        word_ids: torch.Tensor,
        character_ids: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
        label_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return mean negative CRF log-likelihood."""

        emissions = self.forward(
            word_ids=word_ids,
            character_ids=character_ids,
            lengths=lengths,
            mask=mask,
        )

        loss: torch.Tensor = (
            self.crf.negative_log_likelihood(
                emissions=emissions,
                tags=label_ids,
                mask=mask,
            )
        )

        return loss

    def decode(
        self,
        *,
        word_ids: torch.Tensor,
        character_ids: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
    ) -> list[list[int]]:
        """Return highest-scoring valid BIO sequences."""

        emissions = self.forward(
            word_ids=word_ids,
            character_ids=character_ids,
            lengths=lengths,
            mask=mask,
        )

        return self.crf.decode(
            emissions=emissions,
            mask=mask,
        )