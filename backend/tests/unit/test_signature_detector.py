"""Tests for local signature-region detection."""

from __future__ import annotations

import cv2
import numpy as np

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.vision.signature_detector import (
    SignatureDetector,
    exclude_recognized_printed_text,
)
from mask_vault.modules.document_intelligence.vision.types import (
    VisualDetectionCandidate,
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


def _recognized_word(
    text: str,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    confidence: float = 0.99,
    granularity: TextGranularity = TextGranularity.WORD,
) -> ExtractedTextSpan:
    return ExtractedTextSpan(
        text=text,
        bbox=NormalizedBoundingBox(x0=x0, y0=y0, x1=x1, y1=y1),
        confidence=confidence,
        source=TextSource.OCR,
        granularity=granularity,
    )


def _signature_candidate(
    *, x0: float, y0: float, x1: float, y1: float
) -> VisualDetectionCandidate:
    return VisualDetectionCandidate(
        region_type=VisualRegionType.SIGNATURE,
        page_number=1,
        bbox=NormalizedBoundingBox(x0=x0, y0=y0, x1=x1, y1=y1),
        confidence=0.75,
        source=VisualDetectorSource.OPENCV_SIGNATURE,
    )


def test_excludes_printed_payment_label_mistaken_for_signature() -> None:
    image = np.full((400, 1000, 3), 255, dtype=np.uint8)
    cv2.putText(
        image, "Reference:", (200, 150), cv2.FONT_HERSHEY_SIMPLEX,
        1.2, (0, 0, 0), 3, cv2.LINE_AA,
    )
    candidate = _signature_candidate(x0=0.195, y0=0.29, x1=0.45, y1=0.405)
    word = _recognized_word(
        "Reference:", x0=0.2, y0=0.28, x1=0.43, y1=0.41
    )
    assert exclude_recognized_printed_text(image, [candidate], [word]) == []


def test_preserves_actual_signature_beside_printed_label() -> None:
    image = np.full((400, 1000, 3), 255, dtype=np.uint8)
    cv2.putText(
        image, "Signed:", (100, 180), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 0, 0), 2, cv2.LINE_AA,
    )
    points = np.array(
        [[380, 178], [415, 140], [460, 185], [500, 145], [550, 175]],
        dtype=np.int32,
    )
    cv2.polylines(image, [points], False, (0, 0, 0), thickness=4)
    candidate = _signature_candidate(x0=0.36, y0=0.32, x1=0.57, y1=0.5)
    word = _recognized_word("Signed:", x0=0.1, y0=0.37, x1=0.23, y1=0.46)
    assert exclude_recognized_printed_text(image, [candidate], [word]) == [candidate]


def test_does_not_trust_low_confidence_or_line_level_ocr() -> None:
    image = np.full((400, 1000, 3), 255, dtype=np.uint8)
    cv2.putText(
        image, "Reference:", (200, 150), cv2.FONT_HERSHEY_SIMPLEX,
        1.2, (0, 0, 0), 3, cv2.LINE_AA,
    )
    candidate = _signature_candidate(x0=0.195, y0=0.29, x1=0.45, y1=0.405)
    low_conf = _recognized_word(
        "Reference:", x0=0.2, y0=0.28, x1=0.43, y1=0.41,
        confidence=0.54,
    )
    coarse_line = _recognized_word(
        "Reference:", x0=0.2, y0=0.28, x1=0.43, y1=0.41,
        granularity=TextGranularity.LINE,
    )
    assert exclude_recognized_printed_text(image, [candidate], [low_conf]) == [candidate]
    assert exclude_recognized_printed_text(image, [candidate], [coarse_line]) == [
        candidate
    ]


def test_does_not_suppress_signature_with_small_text_overlap() -> None:
    image = np.full((400, 1000, 3), 255, dtype=np.uint8)
    points = np.array(
        [[320, 180], [360, 140], [400, 185], [445, 135], [500, 175]],
        dtype=np.int32,
    )
    cv2.polylines(image, [points], False, (0, 0, 0), thickness=4)
    candidate = _signature_candidate(x0=0.30, y0=0.30, x1=0.53, y1=0.50)
    word = _recognized_word("Date", x0=0.31, y0=0.36, x1=0.35, y1=0.46)
    assert exclude_recognized_printed_text(image, [candidate], [word]) == [candidate]
