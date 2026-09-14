"""Tests for confidence-gated learned layout entity evidence."""

from __future__ import annotations

from collections.abc import Callable

import pytest

import mask_vault.modules.document_intelligence.layout.learned_detector as learned_detector_module
from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.layout.builder import (
    LayoutRepresentationBuilder,
)
from mask_vault.modules.document_intelligence.layout.classifier import (
    LayoutEntityClassifierHead,
    LayoutEntityLabel,
    LayoutEntityPrediction,
)
from mask_vault.modules.document_intelligence.layout.features import (
    LayoutTokenFeature,
    LayoutTokenFeatureBatch,
)
from mask_vault.modules.document_intelligence.layout.learned_detector import (
    LearnedLayoutDetectorConfig,
    LearnedLayoutEntityDetector,
)
from mask_vault.modules.document_intelligence.layout.types import (
    LayoutPage,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectorSource,
    EntityType,
)


def _span(
    text: str,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> ExtractedTextSpan:
    return ExtractedTextSpan(
        text=text,
        bbox=NormalizedBoundingBox(
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
        ),
        confidence=1.0,
        source=TextSource.NATIVE_PDF,
        granularity=TextGranularity.WORD,
    )


def _reordered_person_page() -> PageExtraction:
    """
    Return spans deliberately stored out of reading order.

    Original source order:
        Raman
        Account holder:
        Priya

    Reading order:
        Account holder:
        Priya
        Raman

    This proves the detector cannot rely on PageTextIndex position
    matching PageExtraction.text_spans position.
    """

    return PageExtraction(
        page_number=1,
        width=1000.0,
        height=1400.0,
        source_coordinate_unit="pixels",
        content_kind=PageContentKind.NATIVE_TEXT,
        image_coverage_ratio=0.0,
        text_spans=[
            _span(
                "Raman",
                x0=0.40,
                y0=0.10,
                x1=0.48,
                y1=0.13,
            ),
            _span(
                "Account holder:",
                x0=0.10,
                y0=0.10,
                x1=0.28,
                y1=0.13,
            ),
            _span(
                "Priya",
                x0=0.31,
                y0=0.10,
                x1=0.38,
                y1=0.13,
            ),
        ],
        render_required=False,
    )


def _feature_batch(
    extraction: PageExtraction,
    *,
    hidden_size: int = 4,
) -> tuple[
    LayoutPage,
    LayoutTokenFeatureBatch,
]:
    layout_page = LayoutRepresentationBuilder().build_page(extraction)

    features = tuple(
        LayoutTokenFeature(
            layout_token_index=token.token_index,
            subword_count=1,
            feature_vector=tuple(
                float(token.token_index + offset + 1) for offset in range(hidden_size)
            ),
        )
        for token in layout_page.tokens
    )

    return (
        layout_page,
        LayoutTokenFeatureBatch(
            hidden_size=hidden_size,
            features=features,
            unmapped_layout_token_indices=(),
        ),
    )


def _prediction(
    label: LayoutEntityLabel,
    confidence: float,
) -> LayoutEntityPrediction:
    labels = (
        LayoutEntityLabel.OTHER,
        LayoutEntityLabel.PERSON_NAME,
        LayoutEntityLabel.ORGANIZATION,
        LayoutEntityLabel.LOCATION,
        LayoutEntityLabel.ADDRESS,
    )

    probabilities = tuple(
        confidence if candidate == label else ((1.0 - confidence) / (len(labels) - 1))
        for candidate in labels
    )

    return LayoutEntityPrediction(
        label=label,
        confidence=confidence,
        probabilities=probabilities,
    )


def _patch_predictions(
    monkeypatch: pytest.MonkeyPatch,
    predictions: tuple[
        LayoutEntityPrediction,
        ...,
    ],
) -> None:
    def fake_predict(
        model: LayoutEntityClassifierHead,
        feature_vectors: list[tuple[float, ...]],
        *,
        hidden_size: int,
    ) -> tuple[
        LayoutEntityPrediction,
        ...,
    ]:
        del model
        del hidden_size

        assert len(feature_vectors) == len(predictions)

        return predictions

    predictor: Callable[..., object] = fake_predict

    monkeypatch.setattr(
        learned_detector_module,
        "predict_layout_entity_probabilities",
        predictor,
    )


def _detector(
    *,
    hidden_size: int = 4,
    config: LearnedLayoutDetectorConfig | None = None,
) -> LearnedLayoutEntityDetector:
    model = LayoutEntityClassifierHead(
        hidden_size=hidden_size,
        hidden_width=8,
    )

    return LearnedLayoutEntityDetector(
        model=model,
        hidden_size=hidden_size,
        config=config,
    )


def test_reconstructs_candidate_using_original_span_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction = _reordered_person_page()

    (
        layout_page,
        features,
    ) = _feature_batch(extraction)

    # Reading order is:
    # Account holder:
    # Priya
    # Raman
    assert [token.text for token in layout_page.tokens] == [
        "Account holder:",
        "Priya",
        "Raman",
    ]

    # But the original extraction indices are intentionally:
    # Account holder -> 1
    # Priya          -> 2
    # Raman          -> 0
    assert [token.source_span_index for token in layout_page.tokens] == [
        1,
        2,
        0,
    ]

    _patch_predictions(
        monkeypatch,
        (
            _prediction(
                LayoutEntityLabel.OTHER,
                0.99,
            ),
            _prediction(
                LayoutEntityLabel.PERSON_NAME,
                0.97,
            ),
            _prediction(
                LayoutEntityLabel.PERSON_NAME,
                0.96,
            ),
        ),
    )

    candidates = _detector().detect(
        extraction_page=extraction,
        layout_page=layout_page,
        features=features,
    )

    assert len(candidates) == 1

    candidate = candidates[0]

    assert candidate.entity_type == EntityType.PERSON_NAME

    assert candidate.text == "Priya Raman"

    assert candidate.sources == [DetectorSource.LAYOUT_MODEL]

    assert candidate.start >= 0
    assert candidate.end > candidate.start

    assert candidate.confidence == pytest.approx(0.965)

    assert candidate.bbox.x0 == pytest.approx(0.31)

    assert candidate.bbox.x1 == pytest.approx(0.48)


def test_rejects_predictions_below_configured_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction = _reordered_person_page()

    (
        layout_page,
        features,
    ) = _feature_batch(extraction)

    _patch_predictions(
        monkeypatch,
        (
            _prediction(
                LayoutEntityLabel.OTHER,
                0.99,
            ),
            _prediction(
                LayoutEntityLabel.PERSON_NAME,
                0.94,
            ),
            _prediction(
                LayoutEntityLabel.PERSON_NAME,
                0.94,
            ),
        ),
    )

    detector = _detector(
        config=(
            LearnedLayoutDetectorConfig(
                person_name_threshold=0.95,
                organization_threshold=0.90,
                location_threshold=0.90,
                address_threshold=0.90,
            )
        )
    )

    candidates = detector.detect(
        extraction_page=extraction,
        layout_page=layout_page,
        features=features,
    )

    assert candidates == []


def test_other_predictions_never_create_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction = _reordered_person_page()

    (
        layout_page,
        features,
    ) = _feature_batch(extraction)

    _patch_predictions(
        monkeypatch,
        (
            _prediction(
                LayoutEntityLabel.OTHER,
                0.99,
            ),
            _prediction(
                LayoutEntityLabel.OTHER,
                0.99,
            ),
            _prediction(
                LayoutEntityLabel.OTHER,
                0.99,
            ),
        ),
    )

    candidates = _detector().detect(
        extraction_page=extraction,
        layout_page=layout_page,
        features=features,
    )

    assert candidates == []


def test_rejects_feature_hidden_size_mismatch() -> None:
    extraction = _reordered_person_page()

    (
        layout_page,
        features,
    ) = _feature_batch(
        extraction,
        hidden_size=5,
    )

    detector = _detector(hidden_size=4)

    with pytest.raises(
        ValueError,
        match="hidden size",
    ):
        detector.detect(
            extraction_page=extraction,
            layout_page=layout_page,
            features=features,
        )


def test_rejects_page_number_mismatch() -> None:
    extraction = _reordered_person_page()

    (
        layout_page,
        features,
    ) = _feature_batch(extraction)

    mismatched_page = layout_page.model_copy(
        update={
            "page_number": 2,
        }
    )

    detector = _detector()

    with pytest.raises(
        ValueError,
        match="same page number",
    ):
        detector.detect(
            extraction_page=extraction,
            layout_page=mismatched_page,
            features=features,
        )


def test_config_rejects_invalid_confidence_threshold() -> None:
    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        LearnedLayoutDetectorConfig(address_threshold=1.1)
