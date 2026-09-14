"""Small classification head for frozen LayoutLMv3 token features."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import cast

import torch
from torch import nn


class LayoutEntityLabel(StrEnum):
    """Entity classes evaluated over learned layout-token features."""

    OTHER = "other"
    PERSON_NAME = "person_name"
    ORGANIZATION = "organization"
    LOCATION = "location"
    ADDRESS = "address"


_LAYOUT_ENTITY_LABELS = (
    LayoutEntityLabel.OTHER,
    LayoutEntityLabel.PERSON_NAME,
    LayoutEntityLabel.ORGANIZATION,
    LayoutEntityLabel.LOCATION,
    LayoutEntityLabel.ADDRESS,
)


@dataclass(frozen=True, slots=True)
class LayoutClassificationExample:
    """One frozen encoder feature vector and its supervised label."""

    feature_vector: tuple[float, ...]
    label: LayoutEntityLabel


@dataclass(frozen=True, slots=True)
class LayoutClassifierTrainingSummary:
    """Non-sensitive training information for one classifier run."""

    epoch_count: int
    example_count: int
    hidden_size: int
    final_loss: float


@dataclass(frozen=True, slots=True)
class LayoutEntityPrediction:
    """One confidence-aware classifier prediction."""

    label: LayoutEntityLabel
    confidence: float
    probabilities: tuple[float, ...]


def predict_layout_entity_probabilities(
    model: LayoutEntityClassifierHead,
    feature_vectors: list[tuple[float, ...]],
    *,
    hidden_size: int,
) -> tuple[LayoutEntityPrediction, ...]:
    """Return confidence-aware predictions for frozen token features."""

    if not feature_vectors:
        return ()

    examples = [
        LayoutClassificationExample(
            feature_vector=feature_vector,
            label=LayoutEntityLabel.OTHER,
        )
        for feature_vector in feature_vectors
    ]

    _validate_feature_dimensions(
        examples,
        hidden_size=hidden_size,
    )

    feature_tensor = torch.tensor(
        feature_vectors,
        dtype=torch.float32,
    )

    model.eval()

    with torch.no_grad():
        logits = model(feature_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        confidence_values, class_indices = torch.max(
            probabilities,
            dim=1,
        )

    results: list[LayoutEntityPrediction] = []

    for row_index, class_index in enumerate(class_indices.tolist()):
        probability_row = probabilities[row_index].detach().cpu().tolist()

        results.append(
            LayoutEntityPrediction(
                label=layout_entity_index_to_label(int(class_index)),
                confidence=float(confidence_values[row_index].item()),
                probabilities=tuple(float(value) for value in probability_row),
            )
        )

    return tuple(results)


class LayoutEntityClassifierHead(nn.Module):
    """Small trainable head placed over frozen LayoutLMv3 features."""

    def __init__(
        self,
        *,
        hidden_size: int,
        hidden_width: int = 128,
    ) -> None:
        super().__init__()

        if hidden_size <= 0:
            raise ValueError("hidden_size must be greater than zero.")

        if hidden_width <= 0:
            raise ValueError("hidden_width must be greater than zero.")

        self.network = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(
                hidden_size,
                hidden_width,
            ),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(
                hidden_width,
                len(_LAYOUT_ENTITY_LABELS),
            ),
        )

    def forward(
        self,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """Return unnormalized class scores."""

        output = self.network(features)

        return cast(
            torch.Tensor,
            output,
        )


def layout_entity_label_to_index(
    label: LayoutEntityLabel,
) -> int:
    """Return the stable classifier index for one label."""

    return _LAYOUT_ENTITY_LABELS.index(label)


def layout_entity_index_to_label(
    index: int,
) -> LayoutEntityLabel:
    """Convert a classifier output index back to its semantic label."""

    if index < 0 or index >= len(_LAYOUT_ENTITY_LABELS):
        raise ValueError("Layout entity class index is outside the supported range.")

    return _LAYOUT_ENTITY_LABELS[index]


def layout_entity_labels() -> tuple[
    LayoutEntityLabel,
    ...,
]:
    """Return labels in stable classifier-output order."""

    return _LAYOUT_ENTITY_LABELS


def train_layout_entity_classifier(
    examples: list[LayoutClassificationExample],
    *,
    hidden_size: int,
    epoch_count: int = 120,
    learning_rate: float = 2e-3,
    weight_decay: float = 1e-2,
    random_seed: int = 42,
) -> tuple[
    LayoutEntityClassifierHead,
    LayoutClassifierTrainingSummary,
]:
    """Train a small head over already-frozen encoder features."""

    if not examples:
        raise ValueError("At least one training example is required.")

    if epoch_count <= 0:
        raise ValueError("epoch_count must be greater than zero.")

    _validate_feature_dimensions(
        examples,
        hidden_size=hidden_size,
    )

    torch.manual_seed(random_seed)

    model = LayoutEntityClassifierHead(
        hidden_size=hidden_size,
    )

    feature_tensor = torch.tensor(
        [example.feature_vector for example in examples],
        dtype=torch.float32,
    )

    label_tensor = torch.tensor(
        [layout_entity_label_to_index(example.label) for example in examples],
        dtype=torch.long,
    )

    class_weights = _calculate_class_weights(label_tensor)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    model.train()

    final_loss = 0.0

    for _ in range(epoch_count):
        optimizer.zero_grad(set_to_none=True)

        logits = model(feature_tensor)

        loss = criterion(
            logits,
            label_tensor,
        )

        if not torch.isfinite(loss):
            raise ValueError("Classifier training produced a non-finite loss.")

        loss.backward()
        optimizer.step()

        final_loss = float(loss.detach().item())

    if not isfinite(final_loss):
        raise ValueError("Classifier training did not produce a finite final loss.")

    model.eval()

    return (
        model,
        LayoutClassifierTrainingSummary(
            epoch_count=epoch_count,
            example_count=len(examples),
            hidden_size=hidden_size,
            final_loss=final_loss,
        ),
    )


def predict_layout_entity_labels(
    model: LayoutEntityClassifierHead,
    examples: list[LayoutClassificationExample],
    *,
    hidden_size: int,
) -> tuple[
    LayoutEntityLabel,
    ...,
]:
    """Predict entity labels for frozen feature vectors."""

    if not examples:
        return ()

    _validate_feature_dimensions(
        examples,
        hidden_size=hidden_size,
    )

    feature_tensor = torch.tensor(
        [example.feature_vector for example in examples],
        dtype=torch.float32,
    )

    model.eval()

    with torch.no_grad():
        logits = model(feature_tensor)

        predicted_indices = torch.argmax(
            logits,
            dim=1,
        )

    return tuple(layout_entity_index_to_label(int(index)) for index in predicted_indices.tolist())


def _validate_feature_dimensions(
    examples: list[LayoutClassificationExample],
    *,
    hidden_size: int,
) -> None:
    if hidden_size <= 0:
        raise ValueError("hidden_size must be greater than zero.")

    for example in examples:
        if len(example.feature_vector) != hidden_size:
            raise ValueError("Classifier feature dimension does not match hidden_size.")

        if not all(isfinite(value) for value in example.feature_vector):
            raise ValueError("Classifier features must contain only finite values.")


def _calculate_class_weights(
    labels: torch.Tensor,
) -> torch.Tensor:
    counts = torch.bincount(
        labels,
        minlength=len(_LAYOUT_ENTITY_LABELS),
    ).to(dtype=torch.float32)

    total = counts.sum()

    weights = torch.zeros_like(counts)

    present = counts > 0

    weights[present] = total / (float(len(_LAYOUT_ENTITY_LABELS)) * counts[present])

    return weights
