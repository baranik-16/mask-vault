"""Tests for local learned-layout classifier artifacts."""

from pathlib import Path

import pytest
import torch

from mask_vault.modules.document_intelligence.layout.classifier import (
    LayoutEntityClassifierHead,
    LayoutEntityLabel,
    predict_layout_entity_probabilities,
)
from mask_vault.modules.document_intelligence.layout.classifier_artifact import (
    load_layout_classifier_artifact,
    save_layout_classifier_artifact,
)


def _save_fixture(
    tmp_path: Path,
) -> tuple[
    LayoutEntityClassifierHead,
    Path,
    Path,
]:
    torch.manual_seed(42)

    model = LayoutEntityClassifierHead(
        hidden_size=4,
        hidden_width=8,
    )

    model.eval()

    weights_path = tmp_path / "layout_entity_head.pt"

    metadata_path = tmp_path / "layout_entity_head.json"

    save_layout_classifier_artifact(
        model=model,
        weights_path=weights_path,
        metadata_path=metadata_path,
        encoder_name=("microsoft/layoutlmv3-base"),
        hidden_size=4,
        hidden_width=8,
        training_page_count=150,
        training_seed=1337,
        evaluation_page_count=50,
        evaluation_seed=7331,
    )

    return (
        model,
        weights_path,
        metadata_path,
    )


def test_round_trip_preserves_predictions(
    tmp_path: Path,
) -> None:
    (
        model,
        weights_path,
        metadata_path,
    ) = _save_fixture(tmp_path)

    feature_vectors = [
        (
            0.1,
            0.2,
            0.3,
            0.4,
        ),
        (
            0.9,
            0.3,
            0.2,
            0.1,
        ),
    ]

    before = predict_layout_entity_probabilities(
        model,
        feature_vectors,
        hidden_size=4,
    )

    (
        loaded_model,
        metadata,
    ) = load_layout_classifier_artifact(
        weights_path=weights_path,
        metadata_path=metadata_path,
        expected_encoder_name=("microsoft/layoutlmv3-base"),
    )

    after = predict_layout_entity_probabilities(
        loaded_model,
        feature_vectors,
        hidden_size=4,
    )

    assert metadata.hidden_size == 4
    assert metadata.hidden_width == 8

    assert [item.label for item in before] == [item.label for item in after]

    for original, restored in zip(
        before,
        after,
        strict=True,
    ):
        assert restored.confidence == pytest.approx(
            original.confidence,
            abs=1e-7,
        )

        assert restored.probabilities == pytest.approx(
            original.probabilities,
            abs=1e-7,
        )


def test_rejects_modified_weights(
    tmp_path: Path,
) -> None:
    (
        _,
        weights_path,
        metadata_path,
    ) = _save_fixture(tmp_path)

    with weights_path.open("ab") as file_handle:
        file_handle.write(b"tampered")

    with pytest.raises(
        ValueError,
        match="integrity",
    ):
        load_layout_classifier_artifact(
            weights_path=weights_path,
            metadata_path=metadata_path,
            expected_encoder_name=("microsoft/layoutlmv3-base"),
        )


def test_rejects_encoder_mismatch(
    tmp_path: Path,
) -> None:
    (
        _,
        weights_path,
        metadata_path,
    ) = _save_fixture(tmp_path)

    with pytest.raises(
        ValueError,
        match="encoder",
    ):
        load_layout_classifier_artifact(
            weights_path=weights_path,
            metadata_path=metadata_path,
            expected_encoder_name=("different-layout-model"),
        )


def test_metadata_records_stable_labels(
    tmp_path: Path,
) -> None:
    (
        _,
        weights_path,
        metadata_path,
    ) = _save_fixture(tmp_path)

    (
        _,
        metadata,
    ) = load_layout_classifier_artifact(
        weights_path=weights_path,
        metadata_path=metadata_path,
        expected_encoder_name=("microsoft/layoutlmv3-base"),
    )

    assert metadata.labels == (
        LayoutEntityLabel.OTHER.value,
        LayoutEntityLabel.PERSON_NAME.value,
        LayoutEntityLabel.ORGANIZATION.value,
        LayoutEntityLabel.LOCATION.value,
        LayoutEntityLabel.ADDRESS.value,
    )

    assert len(metadata.weights_sha256) == 64
