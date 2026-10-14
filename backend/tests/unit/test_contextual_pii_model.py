"""Tests for the contextual PII neural encoder."""

import torch
import torch.nn.functional as functional

from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    MODEL_LABELS,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.model import (
    ContextualPiiEncoder,
    ContextualPiiEncoderConfig,
)


def _config(
    *,
    word_dropout: float = 0.0,
) -> ContextualPiiEncoderConfig:
    return ContextualPiiEncoderConfig(
        token_vocabulary_size=20,
        character_vocabulary_size=30,
        token_padding_id=0,
        token_unknown_id=1,
        character_padding_id=0,
        word_embedding_dim=16,
        character_embedding_dim=8,
        character_channels=12,
        character_kernel_size=3,
        lstm_hidden_size=10,
        dropout=0.0,
        word_dropout=word_dropout,
    )


def _batch() -> dict[str, torch.Tensor]:
    return {
        "word_ids": torch.tensor(
            [
                [
                    2,
                    3,
                ],
                [
                    4,
                    0,
                ],
            ],
            dtype=torch.long,
        ),
        "character_ids": torch.tensor(
            [
                [
                    [
                        2,
                        3,
                        4,
                    ],
                    [
                        5,
                        6,
                        7,
                    ],
                ],
                [
                    [
                        8,
                        9,
                        10,
                    ],
                    [
                        0,
                        0,
                        0,
                    ],
                ],
            ],
            dtype=torch.long,
        ),
        "lengths": torch.tensor(
            [
                2,
                1,
            ],
            dtype=torch.long,
        ),
        "mask": torch.tensor(
            [
                [
                    True,
                    True,
                ],
                [
                    True,
                    False,
                ],
            ],
            dtype=torch.bool,
        ),
    }


def test_encoder_returns_expected_emission_shape() -> None:
    torch.manual_seed(
        42,
    )

    model = ContextualPiiEncoder(
        _config(),
    )

    model.eval()

    emissions = model(
        **_batch(),
    )

    assert emissions.shape == (
        2,
        2,
        len(MODEL_LABELS),
    )

    assert torch.equal(
        emissions[
            1,
            1,
        ],
        torch.zeros(
            len(MODEL_LABELS),
        ),
    )


def test_character_encoder_supports_tokens_shorter_than_kernel() -> None:
    model = ContextualPiiEncoder(
        _config(),
    )

    model.eval()

    emissions = model(
        word_ids=torch.tensor(
            [
                [
                    2,
                ],
            ],
            dtype=torch.long,
        ),
        character_ids=torch.tensor(
            [
                [
                    [
                        3,
                    ],
                ],
            ],
            dtype=torch.long,
        ),
        lengths=torch.tensor(
            [
                1,
            ],
            dtype=torch.long,
        ),
        mask=torch.tensor(
            [
                [
                    True,
                ],
            ],
            dtype=torch.bool,
        ),
    )

    assert emissions.shape == (
        1,
        1,
        len(MODEL_LABELS),
    )


def test_character_path_distinguishes_unknown_words() -> None:
    torch.manual_seed(
        42,
    )

    model = ContextualPiiEncoder(
        _config(),
    )

    model.eval()

    emissions = model(
        word_ids=torch.tensor(
            [
                [
                    1,
                ],
                [
                    1,
                ],
            ],
            dtype=torch.long,
        ),
        character_ids=torch.tensor(
            [
                [
                    [
                        2,
                        3,
                        4,
                    ],
                ],
                [
                    [
                        8,
                        9,
                        10,
                    ],
                ],
            ],
            dtype=torch.long,
        ),
        lengths=torch.tensor(
            [
                1,
                1,
            ],
            dtype=torch.long,
        ),
        mask=torch.tensor(
            [
                [
                    True,
                ],
                [
                    True,
                ],
            ],
            dtype=torch.bool,
        ),
    )

    assert not torch.allclose(
        emissions[
            0,
            0,
        ],
        emissions[
            1,
            0,
        ],
    )


def test_encoder_supports_gradient_update() -> None:
    torch.manual_seed(
        42,
    )

    model = ContextualPiiEncoder(
        _config(),
    )

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.01,
    )

    batch = _batch()

    targets = torch.tensor(
        [
            [
                1,
                5,
            ],
            [
                3,
                0,
            ],
        ],
        dtype=torch.long,
    )

    before = (
        model.emission_layer.weight
        .detach()
        .clone()
    )

    emissions = model(
        **batch,
    )

    loss = functional.cross_entropy(
        emissions[
            batch[
                "mask"
            ]
        ],
        targets[
            batch[
                "mask"
            ]
        ],
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    after = (
        model.emission_layer.weight
        .detach()
        .clone()
    )

    assert torch.isfinite(
        loss,
    )

    assert not torch.allclose(
        before,
        after,
    )


def test_rejects_mask_length_mismatch() -> None:
    model = ContextualPiiEncoder(
        _config(),
    )

    batch = _batch()

    batch[
        "lengths"
    ] = torch.tensor(
        [
            1,
            1,
        ],
        dtype=torch.long,
    )

    try:
        model(
            **batch,
        )
    except ValueError as exc:
        assert "Mask token counts" in str(
            exc,
        )
    else:
        raise AssertionError(
            "Expected inconsistent lengths to fail.",
        )