"""Tests for the contextual PII linear-chain CRF."""

import pytest
import torch

from mask_vault.modules.document_intelligence.pii.contextual_model.crf import (
    LinearChainCrf,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiTag,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.labels import (
    LABEL_TO_ID,
    MODEL_LABELS,
)


def _label(
    tag: ContextualPiiTag,
) -> int:
    return LABEL_TO_ID[
        tag
    ]


def test_negative_log_likelihood_is_finite_and_differentiable() -> None:
    torch.manual_seed(
        42,
    )

    crf = LinearChainCrf()

    emissions = torch.randn(
        (
            2,
            3,
            len(MODEL_LABELS),
        ),
        requires_grad=True,
    )

    tags = torch.tensor(
        [
            [
                _label(
                    ContextualPiiTag.B_PERSON_NAME,
                ),
                _label(
                    ContextualPiiTag.I_PERSON_NAME,
                ),
                _label(
                    ContextualPiiTag.OUTSIDE,
                ),
            ],
            [
                _label(
                    ContextualPiiTag.B_LOCATION,
                ),
                _label(
                    ContextualPiiTag.OUTSIDE,
                ),
                _label(
                    ContextualPiiTag.OUTSIDE,
                ),
            ],
        ],
        dtype=torch.long,
    )

    mask = torch.tensor(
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
    )

    loss = crf.negative_log_likelihood(
        emissions=emissions,
        tags=tags,
        mask=mask,
    )

    assert torch.isfinite(
        loss,
    )

    loss.backward()

    assert emissions.grad is not None

    assert torch.isfinite(
        emissions.grad,
    ).all()


def test_viterbi_decode_obeys_bio_start_constraint() -> None:
    crf = LinearChainCrf()

    emissions = torch.full(
        (
            1,
            2,
            len(MODEL_LABELS),
        ),
        fill_value=-10.0,
    )

    b_person = _label(
        ContextualPiiTag.B_PERSON_NAME,
    )

    i_person = _label(
        ContextualPiiTag.I_PERSON_NAME,
    )

    emissions[
        0,
        0,
        i_person,
    ] = 20.0

    emissions[
        0,
        0,
        b_person,
    ] = 19.0

    emissions[
        0,
        1,
        i_person,
    ] = 20.0

    mask = torch.tensor(
        [
            [
                True,
                True,
            ],
        ],
        dtype=torch.bool,
    )

    paths = crf.decode(
        emissions=emissions,
        mask=mask,
    )

    assert paths == [
        [
            b_person,
            i_person,
        ]
    ]


def test_decode_returns_only_real_sequence_lengths() -> None:
    torch.manual_seed(
        7,
    )

    crf = LinearChainCrf()

    emissions = torch.randn(
        (
            2,
            4,
            len(MODEL_LABELS),
        )
    )

    mask = torch.tensor(
        [
            [
                True,
                True,
                True,
                True,
            ],
            [
                True,
                True,
                False,
                False,
            ],
        ],
        dtype=torch.bool,
    )

    paths = crf.decode(
        emissions=emissions,
        mask=mask,
    )

    assert len(
        paths[
            0
        ]
    ) == 4

    assert len(
        paths[
            1
        ]
    ) == 2


def test_rejects_invalid_gold_bio_start() -> None:
    crf = LinearChainCrf()

    emissions = torch.zeros(
        (
            1,
            1,
            len(MODEL_LABELS),
        )
    )

    tags = torch.tensor(
        [
            [
                _label(
                    ContextualPiiTag.I_LOCATION,
                ),
            ],
        ],
        dtype=torch.long,
    )

    mask = torch.tensor(
        [
            [
                True,
            ],
        ],
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="invalid starting label",
    ):
        crf.negative_log_likelihood(
            emissions=emissions,
            tags=tags,
            mask=mask,
        )


def test_rejects_invalid_gold_bio_transition() -> None:
    crf = LinearChainCrf()

    emissions = torch.zeros(
        (
            1,
            2,
            len(MODEL_LABELS),
        )
    )

    tags = torch.tensor(
        [
            [
                _label(
                    ContextualPiiTag.B_PERSON_NAME,
                ),
                _label(
                    ContextualPiiTag.I_LOCATION,
                ),
            ],
        ],
        dtype=torch.long,
    )

    mask = torch.tensor(
        [
            [
                True,
                True,
            ],
        ],
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="invalid label transition",
    ):
        crf.negative_log_likelihood(
            emissions=emissions,
            tags=tags,
            mask=mask,
        )


def test_rejects_non_contiguous_mask() -> None:
    crf = LinearChainCrf()

    emissions = torch.zeros(
        (
            1,
            3,
            len(MODEL_LABELS),
        )
    )

    mask = torch.tensor(
        [
            [
                True,
                False,
                True,
            ],
        ],
        dtype=torch.bool,
    )

    with pytest.raises(
        ValueError,
        match="contiguous",
    ):
        crf.decode(
            emissions=emissions,
            mask=mask,
        )