"""Tests for local signature-region detection."""

from __future__ import annotations

import cv2
import numpy as np

from mask_vault.modules.document_intelligence.vision.signature_detector import (
    SignatureDetector,
)
from mask_vault.modules.document_intelligence.vision.types import (
    VisualDetectorSource,
    VisualRegionType,
)


def test_detect_finds_signature_like_strokes() -> None:
    detector = SignatureDetector()

    image = np.full(
        (200, 400, 3),
        255,
        dtype=np.uint8,
    )

    points = np.array(
        [
            [80, 115],
            [100, 100],
            [120, 123],
            [140, 103],
            [160, 121],
            [180, 105],
            [205, 118],
            [225, 110],
        ],
        dtype=np.int32,
    )

    cv2.polylines(
        image,
        [points],
        isClosed=False,
        color=(0, 0, 0),
        thickness=3,
    )

    detections = detector.detect(
        image,
        page_number=3,
    )

    assert len(detections) >= 1

    detection = detections[0]

    assert detection.region_type == VisualRegionType.SIGNATURE
    assert detection.source == VisualDetectorSource.OPENCV_SIGNATURE
    assert detection.page_number == 3
    assert 0.0 <= detection.bbox.x0 < detection.bbox.x1 <= 1.0
    assert 0.0 <= detection.bbox.y0 < detection.bbox.y1 <= 1.0
    assert detection.confidence == 0.75


def test_detect_ignores_regular_printed_document_text() -> None:
    detector = SignatureDetector()

    image = np.full(
        (600, 900, 3),
        255,
        dtype=np.uint8,
    )

    lines = [
        "ACCOUNT HOLDER BARANI KUMAR",
        "ACCOUNT NUMBER 12345678",
        "SORT CODE 12-34-56",
        "STATEMENT DATE 18 OCT 2026",
    ]

    for index, text in enumerate(lines):
        cv2.putText(
            image,
            text,
            (60, 100 + index * 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    assert detector.detect(
        image,
        page_number=1,
    ) == []


def test_detect_ignores_small_text_like_regions() -> None:
    detector = SignatureDetector()

    image = np.full(
        (1000, 800, 3),
        255,
        dtype=np.uint8,
    )

    for index in range(10):
        cv2.putText(
            image,
            f"Transaction row {index + 1:02d}  125.00",
            (80, 100 + index * 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    assert detector.detect(
        image,
        page_number=1,
    ) == []


def test_detect_returns_empty_for_blank_page() -> None:
    detector = SignatureDetector()

    image = np.full(
        (200, 400, 3),
        255,
        dtype=np.uint8,
    )

    assert detector.detect(
        image,
        page_number=1,
    ) == []


def test_detect_returns_empty_for_empty_image() -> None:
    detector = SignatureDetector()

    image = np.empty(
        (0, 0, 3),
        dtype=np.uint8,
    )

    assert detector.detect(
        image,
        page_number=1,
    ) == []
