"""Tests for local photograph-region detection."""

from __future__ import annotations

import numpy as np
import pytest

from mask_vault.modules.document_intelligence.vision.photo_detector import (
    PhotographDetector,
)
from mask_vault.modules.document_intelligence.vision.types import (
    VisualDetectorSource,
    VisualRegionType,
)


class _FakeFaceClassifier:
    def detectMultiScale(
        self,
        image: np.ndarray,
        *,
        scaleFactor: float,
        minNeighbors: int,
        minSize: tuple[int, int],
    ) -> np.ndarray:
        assert image.ndim == 2
        assert scaleFactor == 1.1
        assert minNeighbors == 5
        assert minSize == (30, 30)

        return np.array(
            [
                [50, 20, 40, 30],
            ],
            dtype=np.int32,
        )


class _NoFaceClassifier:
    def detectMultiScale(
        self,
        image: np.ndarray,
        *,
        scaleFactor: float,
        minNeighbors: int,
        minSize: tuple[int, int],
    ) -> np.ndarray:
        return np.empty(
            (0, 4),
            dtype=np.int32,
        )


def test_detect_returns_expanded_photograph_region() -> None:
    detector = PhotographDetector()
    detector._classifier = _FakeFaceClassifier()  # type: ignore[assignment]

    image = np.zeros(
        (100, 200, 3),
        dtype=np.uint8,
    )

    detections = detector.detect(
        image,
        page_number=2,
    )

    assert len(detections) == 1

    detection = detections[0]

    assert detection.region_type == VisualRegionType.PHOTOGRAPH
    assert detection.source == VisualDetectorSource.OPENCV_FACE
    assert detection.page_number == 2
    assert detection.confidence == pytest.approx(0.85)

    assert detection.bbox.x0 == pytest.approx(0.10)
    assert detection.bbox.y0 == pytest.approx(0.02)
    assert detection.bbox.x1 == pytest.approx(0.60)
    assert detection.bbox.y1 == pytest.approx(0.92)


def test_detect_returns_empty_when_no_face_is_found() -> None:
    detector = PhotographDetector()
    detector._classifier = _NoFaceClassifier()  # type: ignore[assignment]

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    assert detector.detect(
        image,
        page_number=1,
    ) == []


def test_detect_returns_empty_for_empty_image() -> None:
    detector = PhotographDetector()

    image = np.empty(
        (0, 0, 3),
        dtype=np.uint8,
    )

    assert detector.detect(
        image,
        page_number=1,
    ) == []