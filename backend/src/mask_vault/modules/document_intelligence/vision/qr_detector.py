"""OpenCV-based QR-code detection for rendered document pages."""

from __future__ import annotations

import cv2
import numpy as np

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.vision.types import (
    VisualDetectionCandidate,
    VisualDetectorSource,
    VisualRegionType,
)


class QrCodeDetector:
    """Detect QR-code regions in a rendered document page."""

    def __init__(self) -> None:
        self._detector = cv2.QRCodeDetector()

    def detect(
        self,
        image: np.ndarray,
        *,
        page_number: int,
    ) -> list[VisualDetectionCandidate]:
        """Return normalized QR-code regions detected in an image."""

        if image.size == 0:
            return []

        height, width = image.shape[:2]

        if width <= 0 or height <= 0:
            return []

        detections = self._detect_multiple(
            image,
            page_number=page_number,
            width=width,
            height=height,
        )

        if detections:
            return detections

        return self._detect_single(
            image,
            page_number=page_number,
            width=width,
            height=height,
        )

    def _detect_multiple(
        self,
        image: np.ndarray,
        *,
        page_number: int,
        width: int,
        height: int,
    ) -> list[VisualDetectionCandidate]:
        """Detect multiple QR codes when supported by OpenCV."""

        try:
            detected, _, points, _ = self._detector.detectAndDecodeMulti(image)
        except cv2.error:
            return []

        if not detected or points is None:
            return []

        candidates: list[VisualDetectionCandidate] = []

        for qr_points in points:
            bbox = self._normalize_bbox(
                qr_points,
                width=width,
                height=height,
            )

            candidates.append(
                VisualDetectionCandidate(
                    region_type=VisualRegionType.QR_CODE,
                    page_number=page_number,
                    bbox=bbox,
                    confidence=1.0,
                    source=VisualDetectorSource.OPENCV_QR,
                )
            )

        return candidates

    def _detect_single(
        self,
        image: np.ndarray,
        *,
        page_number: int,
        width: int,
        height: int,
    ) -> list[VisualDetectionCandidate]:
        """Fall back to OpenCV's single-QR detector."""

        try:
            _, points, _ = self._detector.detectAndDecode(image)
        except cv2.error:
            return []

        if points is None:
            return []

        bbox = self._normalize_bbox(
            points,
            width=width,
            height=height,
        )

        return [
            VisualDetectionCandidate(
                region_type=VisualRegionType.QR_CODE,
                page_number=page_number,
                bbox=bbox,
                confidence=1.0,
                source=VisualDetectorSource.OPENCV_QR,
            )
        ]

    @staticmethod
    def _normalize_bbox(
        points: np.ndarray,
        *,
        width: int,
        height: int,
    ) -> NormalizedBoundingBox:
        """Convert QR corner coordinates into a normalized bounding box."""

        reshaped = np.asarray(points, dtype=np.float32).reshape(-1, 2)

        x_values = reshaped[:, 0]
        y_values = reshaped[:, 1]

        x0 = float(np.clip(x_values.min() / width, 0.0, 1.0))
        y0 = float(np.clip(y_values.min() / height, 0.0, 1.0))
        x1 = float(np.clip(x_values.max() / width, 0.0, 1.0))
        y1 = float(np.clip(y_values.max() / height, 0.0, 1.0))

        return NormalizedBoundingBox(
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
        )