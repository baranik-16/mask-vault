"""Validated local persistence for the learned layout classifier."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch

from mask_vault.modules.document_intelligence.layout.classifier import (
    LayoutEntityClassifierHead,
    layout_entity_labels,
)

_ARTIFACT_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class LayoutClassifierArtifactMetadata:
    """Non-sensitive metadata describing a learned layout classifier artifact."""

    schema_version: str
    encoder_name: str
    hidden_size: int
    hidden_width: int
    labels: tuple[str, ...]
    training_source: str
    training_page_count: int
    training_seed: int
    evaluation_page_count: int
    evaluation_seed: int
    weights_sha256: str


def save_layout_classifier_artifact(
    *,
    model: LayoutEntityClassifierHead,
    weights_path: Path,
    metadata_path: Path,
    encoder_name: str,
    hidden_size: int,
    hidden_width: int,
    training_page_count: int,
    training_seed: int,
    evaluation_page_count: int,
    evaluation_seed: int,
) -> LayoutClassifierArtifactMetadata:
    """Persist classifier weights with integrity-protected metadata."""

    if hidden_size <= 0:
        raise ValueError("hidden_size must be greater than zero.")

    if hidden_width <= 0:
        raise ValueError("hidden_width must be greater than zero.")

    if training_page_count <= 0:
        raise ValueError("training_page_count must be greater than zero.")

    if evaluation_page_count <= 0:
        raise ValueError("evaluation_page_count must be greater than zero.")

    weights_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_weights_path = weights_path.with_suffix(f"{weights_path.suffix}.tmp")

    temporary_metadata_path = metadata_path.with_suffix(f"{metadata_path.suffix}.tmp")

    try:
        torch.save(
            model.state_dict(),
            temporary_weights_path,
        )

        weights_sha256 = _sha256_file(temporary_weights_path)

        metadata = LayoutClassifierArtifactMetadata(
            schema_version=(_ARTIFACT_SCHEMA_VERSION),
            encoder_name=encoder_name,
            hidden_size=hidden_size,
            hidden_width=hidden_width,
            labels=tuple(label.value for label in layout_entity_labels()),
            training_source=("reproducible_synthetic_layout_corpus"),
            training_page_count=(training_page_count),
            training_seed=training_seed,
            evaluation_page_count=(evaluation_page_count),
            evaluation_seed=(evaluation_seed),
            weights_sha256=(weights_sha256),
        )

        temporary_metadata_path.write_text(
            json.dumps(
                asdict(metadata),
                indent=2,
            ),
            encoding="utf-8",
        )

        os.replace(
            temporary_weights_path,
            weights_path,
        )

        os.replace(
            temporary_metadata_path,
            metadata_path,
        )

    finally:
        temporary_weights_path.unlink(missing_ok=True)

        temporary_metadata_path.unlink(missing_ok=True)

    return metadata


def load_layout_classifier_artifact(
    *,
    weights_path: Path,
    metadata_path: Path,
    expected_encoder_name: str,
) -> tuple[
    LayoutEntityClassifierHead,
    LayoutClassifierArtifactMetadata,
]:
    """Load and validate a local classifier artifact."""

    if not weights_path.is_file():
        raise FileNotFoundError(f"Classifier weights not found: {weights_path}")

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Classifier metadata not found: {metadata_path}")

    metadata = _load_metadata(metadata_path)

    if metadata.schema_version != _ARTIFACT_SCHEMA_VERSION:
        raise ValueError("Unsupported layout classifier artifact schema.")

    if metadata.encoder_name != expected_encoder_name:
        raise ValueError("Classifier encoder does not match the configured LayoutLMv3 encoder.")

    expected_labels = tuple(label.value for label in layout_entity_labels())

    if metadata.labels != expected_labels:
        raise ValueError("Classifier label ordering does not match runtime labels.")

    actual_sha256 = _sha256_file(weights_path)

    if actual_sha256 != metadata.weights_sha256:
        raise ValueError("Classifier weights failed integrity verification.")

    model = LayoutEntityClassifierHead(
        hidden_size=metadata.hidden_size,
        hidden_width=metadata.hidden_width,
    )

    loaded_state = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True,
    )

    state_dict = cast(
        dict[str, torch.Tensor],
        loaded_state,
    )

    model.load_state_dict(state_dict)

    model.eval()

    return (
        model,
        metadata,
    )


def _load_metadata(
    metadata_path: Path,
) -> LayoutClassifierArtifactMetadata:
    raw: Any = json.loads(metadata_path.read_text(encoding="utf-8"))

    if not isinstance(
        raw,
        dict,
    ):
        raise ValueError("Classifier metadata must contain a JSON object.")

    labels_raw = raw.get("labels")

    if not isinstance(
        labels_raw,
        list,
    ):
        raise ValueError("Classifier metadata labels must contain a JSON array.")

    return LayoutClassifierArtifactMetadata(
        schema_version=str(raw["schema_version"]),
        encoder_name=str(raw["encoder_name"]),
        hidden_size=int(raw["hidden_size"]),
        hidden_width=int(raw["hidden_width"]),
        labels=tuple(str(value) for value in labels_raw),
        training_source=str(raw["training_source"]),
        training_page_count=int(raw["training_page_count"]),
        training_seed=int(raw["training_seed"]),
        evaluation_page_count=int(raw["evaluation_page_count"]),
        evaluation_seed=int(raw["evaluation_seed"]),
        weights_sha256=str(raw["weights_sha256"]),
    )


def _sha256_file(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file_handle:
        while chunk := file_handle.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()
