"""Tests for visual QR-code detection."""

from __future__ import annotations

import numpy as np
import pytest

from mask_vault.modules.document_intelligence.vision.qr_detector import (
    QrCodeDetector,
)
from mask_vault.modules.document_intelligence.vision.types import (
    VisualDetectorSource,
    VisualRegionType,
)


class _MultipleQrDetector:
    def detectAndDecodeMulti(self, image: np.ndarray) -> tuple[bool, tuple[str], np.ndarray, None]:
        points = np.array(
            [
                [
                    [20.0, 10.0],
                    [60.0, 10.0],
                    [60.0, 50.0],
                    [20.0, 50.0],
                ]
            ],
            dtype=np.float32,
        )
        return True, ("example",), points, None

    def detectAndDecode(self, image: np.ndarray) -> tuple[str, None, None]:
        return "", None, None


class _SingleQrDetector:
    def detectAndDecodeMulti(
        self,
        image: np.ndarray,
    ) -> tuple[bool, tuple[()], None, None]:
        return False, (), None, None

    def detectAndDecode(self, image: np.ndarray) -> tuple[str, np.ndarray, None]:
        points = np.array(
            [
                [
                    [10.0, 20.0],
                    [50.0, 20.0],
                    [50.0, 60.0],
                    [10.0, 60.0],
                ]
            ],
            dtype=np.float32,
        )
        return "example", points, None


def test_detect_returns_normalized_multiple_qr_region() -> None:
    detector = QrCodeDetector()
    detector._detector = _MultipleQrDetector()  # type: ignore[assignment]

    image = np.zeros((100, 200, 3), dtype=np.uint8)

    detections = detector.detect(
        image,
        page_number=2,
    )

    assert len(detections) == 1

    detection = detections[0]

    assert detection.region_type == VisualRegionType.QR_CODE
    assert detection.source == VisualDetectorSource.OPENCV_QR
    assert detection.page_number == 2
    assert detection.confidence == 1.0

    assert detection.bbox.x0 == pytest.approx(0.10)
    assert detection.bbox.y0 == pytest.approx(0.10)
    assert detection.bbox.x1 == pytest.approx(0.30)
    assert detection.bbox.y1 == pytest.approx(0.50)


def test_detect_falls_back_to_single_qr_detection() -> None:
    detector = QrCodeDetector()
    detector._detector = _SingleQrDetector()  # type: ignore[assignment]

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    detections = detector.detect(
        image,
        page_number=1,
    )

    assert len(detections) == 1

    detection = detections[0]

    assert detection.bbox.x0 == pytest.approx(0.10)
    assert detection.bbox.y0 == pytest.approx(0.20)
    assert detection.bbox.x1 == pytest.approx(0.50)
    assert detection.bbox.y1 == pytest.approx(0.60)


def test_detect_returns_empty_list_for_empty_image() -> None:
    detector = QrCodeDetector()

    image = np.empty((0, 0, 3), dtype=np.uint8)

    assert detector.detect(image, page_number=1) == []