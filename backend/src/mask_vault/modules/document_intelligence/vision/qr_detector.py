"""Conservative local QR-region detection."""

from __future__ import annotations

from collections.abc import Sequence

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
    """Detect QR regions while rejecting weak geometric false positives."""

    _DECODED_CONFIDENCE = 1.0
    _STRUCTURAL_CONFIDENCE = 0.90

    _MIN_SIDE_RATIO = 0.01
    _MAX_SIDE_RATIO = 0.80

    def __init__(self) -> None:
        self._detector = cv2.QRCodeDetector()

    def detect(
        self,
        image: np.ndarray,
        *,
        page_number: int,
    ) -> list[VisualDetectionCandidate]:
        if image.size == 0:
            return []

        grayscale = self._to_grayscale(image)

        image_height, image_width = grayscale.shape[:2]

        if image_height <= 0 or image_width <= 0:
            return []

        detector = self._detector

        candidates = self._detect_multi(
            detector=detector,
            grayscale=grayscale,
            page_number=page_number,
        )

        if not candidates:
            single = self._detect_single(
                detector=detector,
                grayscale=grayscale,
                page_number=page_number,
            )

            if single is not None:
                candidates.append(single)

        return self._deduplicate(candidates)

    def _detect_multi(
        self,
        *,
        detector: cv2.QRCodeDetector,
        grayscale: np.ndarray,
        page_number: int,
    ) -> list[VisualDetectionCandidate]:
        method = getattr(
            detector,
            "detectAndDecodeMulti",
            None,
        )

        if method is None:
            return []

        try:
            result = method(grayscale)
        except cv2.error:
            return []

        if not isinstance(result, tuple) or len(result) < 3:
            return []

        success = bool(result[0])

        decoded_info = result[1]
        points = result[2]

        if not success or points is None:
            return []

        point_array = np.asarray(
            points,
            dtype=np.float32,
        )

        if point_array.ndim == 2:
            point_array = point_array[
                np.newaxis,
                ...,
            ]

        decoded_values: Sequence[object] = (
            decoded_info
            if isinstance(
                decoded_info,
                (list, tuple),
            )
            else ()
        )

        output: list[VisualDetectionCandidate] = []

        for index, polygon in enumerate(point_array):
            payload = str(decoded_values[index]) if index < len(decoded_values) else ""

            candidate = self._candidate_from_polygon(
                grayscale=grayscale,
                polygon=polygon,
                payload=payload,
                page_number=page_number,
            )

            if candidate is not None:
                output.append(candidate)

        return output

    def _detect_single(
        self,
        *,
        detector: cv2.QRCodeDetector,
        grayscale: np.ndarray,
        page_number: int,
    ) -> VisualDetectionCandidate | None:
        try:
            payload, points, _ = detector.detectAndDecode(grayscale)
        except cv2.error:
            return None

        if points is None:
            return None

        return self._candidate_from_polygon(
            grayscale=grayscale,
            polygon=np.asarray(
                points,
                dtype=np.float32,
            ),
            payload=str(payload or ""),
            page_number=page_number,
        )

    def _candidate_from_polygon(
        self,
        *,
        grayscale: np.ndarray,
        polygon: np.ndarray,
        payload: str,
        page_number: int,
    ) -> VisualDetectionCandidate | None:
        points = np.asarray(
            polygon,
            dtype=np.float32,
        ).reshape(
            -1,
            2,
        )

        if len(points) < 4:
            return None

        if not np.isfinite(points).all():
            return None

        image_height, image_width = grayscale.shape[:2]

        x0 = max(
            0,
            int(np.floor(points[:, 0].min())),
        )

        y0 = max(
            0,
            int(np.floor(points[:, 1].min())),
        )

        x1 = min(
            image_width,
            int(np.ceil(points[:, 0].max())),
        )

        y1 = min(
            image_height,
            int(np.ceil(points[:, 1].max())),
        )

        region_width = x1 - x0
        region_height = y1 - y0

        if region_width <= 0 or region_height <= 0:
            return None

        width_ratio = region_width / image_width

        height_ratio = region_height / image_height

        if (
            width_ratio < self._MIN_SIDE_RATIO
            or height_ratio < self._MIN_SIDE_RATIO
            or width_ratio > self._MAX_SIDE_RATIO
            or height_ratio > self._MAX_SIDE_RATIO
        ):
            return None

        payload_decoded = bool(payload.strip())

        structurally_valid = self._has_finder_pattern_evidence(
            grayscale[
                y0:y1,
                x0:x1,
            ]
        )

        if not payload_decoded and not structurally_valid:
            return None

        confidence = self._DECODED_CONFIDENCE if payload_decoded else self._STRUCTURAL_CONFIDENCE

        return VisualDetectionCandidate(
            region_type=(VisualRegionType.QR_CODE),
            page_number=page_number,
            bbox=NormalizedBoundingBox(
                x0=x0 / image_width,
                y0=y0 / image_height,
                x1=x1 / image_width,
                y1=y1 / image_height,
            ),
            confidence=confidence,
            source=(VisualDetectorSource.OPENCV_QR),
        )

    @staticmethod
    def _has_finder_pattern_evidence(
        crop: np.ndarray,
    ) -> bool:
        """Require multiple nested square finder-pattern structures."""

        if crop.size == 0 or crop.shape[0] < 21 or crop.shape[1] < 21:
            return False

        binary = cv2.threshold(
            crop,
            0,
            255,
            (cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU),
        )[1]

        contours, hierarchy = cv2.findContours(
            binary,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if hierarchy is None or not contours:
            return False

        hierarchy_rows = hierarchy[0]

        finder_centres: list[tuple[float, float]] = []

        for index, contour in enumerate(contours):
            x, y, width, height = cv2.boundingRect(contour)

            if width < 7 or height < 7:
                continue

            aspect = width / height if height else 0.0

            if aspect < 0.70 or aspect > 1.30:
                continue

            depth = 0

            child = int(hierarchy_rows[index][2])

            while child >= 0 and depth < 8:
                depth += 1

                child = int(hierarchy_rows[child][2])

            if depth < 3:
                continue

            centre = (
                x + width / 2.0,
                y + height / 2.0,
            )

            if any(
                ((centre[0] - other[0]) ** 2 + (centre[1] - other[1]) ** 2) ** 0.5
                < min(
                    width,
                    height,
                )
                * 0.35
                for other in finder_centres
            ):
                continue

            finder_centres.append(centre)

        return len(finder_centres) >= 3

    @staticmethod
    def _to_grayscale(
        image: np.ndarray,
    ) -> np.ndarray:
        if image.ndim == 2:
            return image

        return cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY,
        )

    @staticmethod
    def _deduplicate(
        candidates: list[VisualDetectionCandidate],
    ) -> list[VisualDetectionCandidate]:
        output: list[VisualDetectionCandidate] = []

        for candidate in candidates:
            if any(
                _bbox_iou(
                    candidate.bbox,
                    existing.bbox,
                )
                >= 0.80
                for existing in output
            ):
                continue

            output.append(candidate)

        return output


def _bbox_iou(
    first: NormalizedBoundingBox,
    second: NormalizedBoundingBox,
) -> float:
    x0 = max(
        first.x0,
        second.x0,
    )

    y0 = max(
        first.y0,
        second.y0,
    )

    x1 = min(
        first.x1,
        second.x1,
    )

    y1 = min(
        first.y1,
        second.y1,
    )

    intersection = max(
        0.0,
        x1 - x0,
    ) * max(
        0.0,
        y1 - y0,
    )

    first_area = (first.x1 - first.x0) * (first.y1 - first.y0)

    second_area = (second.x1 - second.x0) * (second.y1 - second.y0)

    union = first_area + second_area - intersection

    if union <= 0:
        return 0.0

    return intersection / union
