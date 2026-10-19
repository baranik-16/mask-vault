"""Regression tests for conservative QR acceptance."""

from __future__ import annotations

import cv2
import numpy as np

from mask_vault.modules.document_intelligence.vision.qr_detector import (
    QrCodeDetector,
)

_POINTS = np.array(
    [
        [
            [20.0, 20.0],
            [100.0, 20.0],
            [100.0, 100.0],
            [20.0, 100.0],
        ]
    ],
    dtype=np.float32,
)


class _DecodedQrDetector:
    def detectAndDecodeMulti(
        self,
        image: np.ndarray,
    ):
        del image

        return (
            True,
            ("MASKVAULT-TEST",),
            _POINTS,
            (),
        )

    def detectAndDecode(
        self,
        image: np.ndarray,
    ):
        del image

        return (
            "",
            None,
            None,
        )


class _GeometryOnlyDetector:
    def detectAndDecodeMulti(
        self,
        image: np.ndarray,
    ):
        del image

        return (
            True,
            ("",),
            _POINTS,
            (),
        )

    def detectAndDecode(
        self,
        image: np.ndarray,
    ):
        del image

        return (
            "",
            None,
            None,
        )


def test_accepts_successfully_decoded_qr(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        cv2,
        "QRCodeDetector",
        lambda: _DecodedQrDetector(),
    )

    image = np.full(
        (140, 140),
        255,
        dtype=np.uint8,
    )

    detections = QrCodeDetector().detect(
        image,
        page_number=1,
    )

    assert len(detections) == 1
    assert detections[0].confidence == 1.0


def test_rejects_geometry_without_decode_or_qr_structure(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        cv2,
        "QRCodeDetector",
        lambda: _GeometryOnlyDetector(),
    )

    image = np.full(
        (140, 140),
        255,
        dtype=np.uint8,
    )

    # Add printed-like lines inside the proposed box.
    for y in range(
        35,
        90,
        10,
    ):
        cv2.line(
            image,
            (30, y),
            (90, y),
            0,
            2,
        )

    detections = QrCodeDetector().detect(
        image,
        page_number=1,
    )

    assert detections == []
