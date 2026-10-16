"""Tests for the complete contextual PII neural sequence model."""

from itertools import pairwise

import torch

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiTag,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    LABEL_TO_ID,
    MODEL_LABELS,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.model import (
    ContextualPiiEncoderConfig,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.sequence_model import (
    ContextualPiiModel,
)


def _config() -> ContextualPiiEncoderConfig:
    return ContextualPiiEncoderConfig(
        token_vocabulary_size=30,
        character_vocabulary_size=40,
        token_padding_id=0,
        token_unknown_id=1,
        character_padding_id=0,
        word_embedding_dim=16,
        character_embedding_dim=8,
        character_channels=12,
        character_kernel_size=3,
        lstm_hidden_size=10,
        dropout=0.0,
        word_dropout=0.0,
    )


def _batch() -> dict[str, torch.Tensor]:
    return {
        "word_ids": torch.tensor(
            [
                [
                    2,
                    3,
                    4,
                ],
                [
                    5,
                    6,
                    0,
                ],
            ],
            dtype=torch.long,
        ),
        "character_ids": torch.tensor(
            [
                [
                    [2, 3, 4],
                    [5, 6, 7],
                    [8, 9, 10],
                ],
                [
                    [11, 12, 13],
                    [14, 15, 16],
                    [0, 0, 0],
                ],
            ],
            dtype=torch.long,
        ),
        "lengths": torch.tensor(
            [
                3,
                2,
            ],
            dtype=torch.long,
        ),
        "mask": torch.tensor(
            [
                [
                    True,
                    True,
                    True,
                ],
                [
                    True,
                    True,
                    False,
                ],
            ],
            dtype=torch.bool,
        ),
        "label_ids": torch.tensor(
            [
                [
                    LABEL_TO_ID[
                        ContextualPiiTag.B_PERSON_NAME
                    ],
                    LABEL_TO_ID[
                        ContextualPiiTag.I_PERSON_NAME
                    ],
                    LABEL_TO_ID[
                        ContextualPiiTag.OUTSIDE
                    ],
                ],
                [
                    LABEL_TO_ID[
                        ContextualPiiTag.B_LOCATION
                    ],
                    LABEL_TO_ID[
                        ContextualPiiTag.OUTSIDE
                    ],
                    LABEL_TO_ID[
                        ContextualPiiTag.OUTSIDE
                    ],
                ],
            ],
            dtype=torch.long,
        ),
    }


def test_complete_model_returns_emissions() -> None:
    torch.manual_seed(
        42,
    )

    model = ContextualPiiModel(
        _config(),
    )

    model.eval()

    batch = _batch()

    emissions = model(
        word_ids=batch["word_ids"],
        character_ids=batch["character_ids"],
        lengths=batch["lengths"],
        mask=batch["mask"],
    )

    assert emissions.shape == (
        2,
        3,
        len(MODEL_LABELS),
    )


def test_complete_model_loss_is_finite() -> None:
    torch.manual_seed(
        42,
    )

    model = ContextualPiiModel(
        _config(),
    )

    model.train()

    batch = _batch()

    loss = model.loss(
        word_ids=batch["word_ids"],
        character_ids=batch["character_ids"],
        lengths=batch["lengths"],
        mask=batch["mask"],
        label_ids=batch["label_ids"],
    )

    assert torch.isfinite(
        loss,
    )


def test_complete_model_backpropagates_through_encoder_and_crf() -> None:
    torch.manual_seed(
        42,
    )

    model = ContextualPiiModel(
        _config(),
    )

    model.train()

    batch = _batch()

    loss = model.loss(
        word_ids=batch["word_ids"],
        character_ids=batch["character_ids"],
        lengths=batch["lengths"],
        mask=batch["mask"],
        label_ids=batch["label_ids"],
    )

    loss.backward()

    assert (
        model.encoder.word_embedding.weight.grad
        is not None
    )

    assert (
        model.encoder.character_embedding.weight.grad
        is not None
    )

    assert (
        model.encoder.emission_layer.weight.grad
        is not None
    )

    assert (
        model.crf.transitions.grad
        is not None
    )


def test_complete_model_supports_optimizer_step() -> None:
    torch.manual_seed(
        42,
    )

    model = ContextualPiiModel(
        _config(),
    )

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.01,
    )

    batch = _batch()

    before = (
        model.encoder.word_embedding.weight
        .detach()
        .clone()
    )

    loss = model.loss(
        word_ids=batch["word_ids"],
        character_ids=batch["character_ids"],
        lengths=batch["lengths"],
        mask=batch["mask"],
        label_ids=batch["label_ids"],
    )

    optimizer.zero_grad()
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=5.0,
    )

    optimizer.step()

    after = (
        model.encoder.word_embedding.weight
        .detach()
        .clone()
    )

    assert not torch.allclose(
        before,
        after,
    )


def test_complete_model_decodes_bio_valid_paths() -> None:
    torch.manual_seed(
        42,
    )

    model = ContextualPiiModel(
        _config(),
    )

    model.eval()

    batch = _batch()

    paths = model.decode(
        word_ids=batch["word_ids"],
        character_ids=batch["character_ids"],
        lengths=batch["lengths"],
        mask=batch["mask"],
    )

    assert [
        len(path)
        for path in paths
    ] == [
        3,
        2,
    ]

    for path in paths:
        first_label = MODEL_LABELS[
            path[0]
        ]

        assert not first_label.value.startswith(
            "I-"
        )

        for previous_id, current_id in pairwise(
            path,
        ):
            previous = MODEL_LABELS[
                previous_id
            ].value

            current = MODEL_LABELS[
                current_id
            ].value

            if not current.startswith(
                "I-"
            ):
                continue

            assert previous.startswith(
                ("B-", "I-")
            )

            assert (
                previous[2:]
                == current[2:]
            )