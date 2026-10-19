"""Tests for conservative QR recovery on difficult scans."""

from __future__ import annotations

import cv2
import numpy as np

from mask_vault.modules.document_intelligence.vision.qr_fallback import (
    detect_qr_fallback,
)
from mask_vault.modules.document_intelligence.vision.types import (
    VisualRegionType,
)


def _finder(
    image: np.ndarray,
    *,
    x: int,
    y: int,
    size: int = 70,
) -> None:
    cv2.rectangle(
        image,
        (
            x,
            y,
        ),
        (
            x + size,
            y + size,
        ),
        0,
        -1,
    )

    inset = 10

    cv2.rectangle(
        image,
        (
            x + inset,
            y + inset,
        ),
        (
            x + size - inset,
            y + size - inset,
        ),
        255,
        -1,
    )

    inset = 22

    cv2.rectangle(
        image,
        (
            x + inset,
            y + inset,
        ),
        (
            x + size - inset,
            y + size - inset,
        ),
        0,
        -1,
    )


def test_fallback_finds_three_qr_finder_patterns() -> None:
    image = np.full(
        (
            500,
            700,
        ),
        255,
        dtype=np.uint8,
    )

    _finder(
        image,
        x=100,
        y=100,
    )
    _finder(
        image,
        x=330,
        y=100,
    )
    _finder(
        image,
        x=100,
        y=330,
    )

    detections = detect_qr_fallback(
        image,
        page_number=1,
    )

    assert len(detections) >= 1
    assert detections[0].region_type is VisualRegionType.QR_CODE


def test_fallback_rejects_single_square_structure() -> None:
    image = np.full(
        (
            500,
            700,
        ),
        255,
        dtype=np.uint8,
    )

    _finder(
        image,
        x=200,
        y=160,
    )

    detections = detect_qr_fallback(
        image,
        page_number=1,
    )

    assert detections == []


def test_fallback_returns_empty_for_blank_page() -> None:
    image = np.full(
        (
            500,
            700,
        ),
        255,
        dtype=np.uint8,
    )

    assert (
        detect_qr_fallback(
            image,
            page_number=1,
        )
        == []
    )
