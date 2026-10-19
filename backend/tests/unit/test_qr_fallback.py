"""Tests for conservative QR fallback recovery."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from mask_vault.modules.document_intelligence.vision.qr_fallback import (
    detect_qr_fallback,
)
from mask_vault.modules.document_intelligence.vision.types import (
    VisualRegionType,
)


class _StaticArucoDetector:
    def detectMulti(
        self,
        image: np.ndarray,
    ) -> tuple[
        bool,
        np.ndarray,
    ]:
        del image

        points = np.asarray(
            [
                [
                    [
                        100.0,
                        100.0,
                    ],
                    [
                        200.0,
                        100.0,
                    ],
                    [
                        200.0,
                        200.0,
                    ],
                    [
                        100.0,
                        200.0,
                    ],
                ]
            ],
            dtype=np.float32,
        )

        return (
            True,
            points,
        )


def _draw_finder(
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

    cv2.rectangle(
        image,
        (
            x + 10,
            y + 10,
        ),
        (
            x + size - 10,
            y + size - 10,
        ),
        255,
        -1,
    )

    cv2.rectangle(
        image,
        (
            x + 22,
            y + 22,
        ),
        (
            x + size - 22,
            y + size - 22,
        ),
        0,
        -1,
    )


def test_aruco_geometry_becomes_qr_region(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cv2,
        "QRCodeDetectorAruco",
        _StaticArucoDetector,
    )

    image = np.full(
        (
            600,
            800,
        ),
        255,
        dtype=np.uint8,
    )

    detections = detect_qr_fallback(
        image,
        page_number=1,
        document_type="pan_card",
    )

    assert len(detections) == 1

    assert detections[0].region_type is VisualRegionType.QR_CODE


def test_blank_page_has_no_qr() -> None:
    image = np.full(
        (
            600,
            800,
        ),
        255,
        dtype=np.uint8,
    )

    assert (
        detect_qr_fallback(
            image,
            page_number=1,
            document_type="pan_card",
        )
        == []
    )


def test_three_generic_nested_squares_are_not_accepted_as_qr() -> None:
    image = np.full(
        (
            600,
            800,
        ),
        255,
        dtype=np.uint8,
    )

    _draw_finder(
        image,
        x=100,
        y=100,
    )

    _draw_finder(
        image,
        x=330,
        y=100,
    )

    _draw_finder(
        image,
        x=100,
        y=330,
    )

    assert (
        detect_qr_fallback(
            image,
            page_number=1,
            document_type="pan_card",
        )
        == []
    )


def test_plain_document_shapes_do_not_create_qr() -> None:
    image = np.full(
        (
            900,
            700,
        ),
        255,
        dtype=np.uint8,
    )

    for y in range(
        100,
        800,
        45,
    ):
        cv2.rectangle(
            image,
            (
                75,
                y,
            ),
            (
                625,
                y + 20,
            ),
            0,
            2,
        )

    assert (
        detect_qr_fallback(
            image,
            page_number=1,
            document_type="pan_card",
        )
        == []
    )
