"""Tests for the frozen-feature layout classifier head."""

from math import isfinite

import pytest
import torch

from mask_vault.modules.document_intelligence.layout.classifier import (
    LayoutClassificationExample,
    LayoutEntityClassifierHead,
    LayoutEntityLabel,
    layout_entity_index_to_label,
    layout_entity_label_to_index,
    predict_layout_entity_labels,
    train_layout_entity_classifier,
)


def _example(
    values: tuple[float, ...],
    label: LayoutEntityLabel,
) -> LayoutClassificationExample:
    return LayoutClassificationExample(
        feature_vector=values,
        label=label,
    )


def test_label_indices_round_trip() -> None:
    labels = (
        LayoutEntityLabel.OTHER,
        LayoutEntityLabel.PERSON_NAME,
        LayoutEntityLabel.ORGANIZATION,
        LayoutEntityLabel.LOCATION,
        LayoutEntityLabel.ADDRESS,
    )

    for label in labels:
        index = layout_entity_label_to_index(label)

        assert layout_entity_index_to_label(index) == label


def test_classifier_head_returns_expected_shape() -> None:
    model = LayoutEntityClassifierHead(
        hidden_size=4,
        hidden_width=8,
    )

    features = torch.ones(
        (3, 4),
        dtype=torch.float32,
    )

    logits = model(features)

    assert logits.shape == (
        3,
        5,
    )


def test_training_returns_finite_summary() -> None:
    examples = [
        _example(
            (1.0, 0.0, 0.0, 0.0),
            LayoutEntityLabel.OTHER,
        ),
        _example(
            (0.0, 1.0, 0.0, 0.0),
            LayoutEntityLabel.PERSON_NAME,
        ),
        _example(
            (0.0, 0.0, 1.0, 0.0),
            LayoutEntityLabel.ORGANIZATION,
        ),
        _example(
            (0.0, 0.0, 0.0, 1.0),
            LayoutEntityLabel.LOCATION,
        ),
        _example(
            (1.0, 1.0, 0.0, 0.0),
            LayoutEntityLabel.ADDRESS,
        ),
    ]

    model, summary = train_layout_entity_classifier(
        examples,
        hidden_size=4,
        epoch_count=3,
    )

    assert summary.example_count == 5
    assert summary.hidden_size == 4
    assert isfinite(summary.final_loss)

    predictions = predict_layout_entity_labels(
        model,
        examples,
        hidden_size=4,
    )

    assert len(predictions) == 5


def test_rejects_inconsistent_feature_dimensions() -> None:
    examples = [
        _example(
            (1.0, 2.0),
            LayoutEntityLabel.OTHER,
        )
    ]

    with pytest.raises(
        ValueError,
        match="dimension",
    ):
        train_layout_entity_classifier(
            examples,
            hidden_size=4,
        )
