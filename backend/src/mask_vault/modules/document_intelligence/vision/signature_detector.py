"""Local signature-region detection using conservative stroke analysis."""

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


class SignatureDetector:
    """Detect likely handwritten signature regions in document page images."""

    def detect(
        self,
        image: np.ndarray,
        *,
        page_number: int,
    ) -> list[VisualDetectionCandidate]:
        if image.size == 0:
            return []

        height, width = image.shape[:2]

        if height <= 0 or width <= 0:
            return []

        grayscale = self._to_grayscale(image)

        binary = cv2.threshold(
            grayscale,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (9, 3),
        )

        grouped = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=1,
        )

        contours, _ = cv2.findContours(
            grouped,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        detections: list[VisualDetectionCandidate] = []

        for contour in contours:
            x, y, region_width, region_height = cv2.boundingRect(
                contour
            )

            if not self._looks_like_signature(
                binary=binary,
                x=x,
                y=y,
                width=region_width,
                height=region_height,
                image_width=width,
                image_height=height,
            ):
                continue

            detections.append(
                VisualDetectionCandidate(
                    region_type=VisualRegionType.SIGNATURE,
                    page_number=page_number,
                    bbox=self._normalized_bbox(
                        x=x,
                        y=y,
                        width=region_width,
                        height=region_height,
                        image_width=width,
                        image_height=height,
                    ),
                    confidence=0.75,
                    source=VisualDetectorSource.OPENCV_SIGNATURE,
                )
            )

        return detections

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
    def _looks_like_signature(
        *,
        binary: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        image_width: int,
        image_height: int,
    ) -> bool:
        if width < 40 or height < 8:
            return False

        if height > image_height * 0.20:
            return False

        if width > image_width * 0.70:
            return False

        aspect_ratio = width / max(height, 1)

        if not 1.8 <= aspect_ratio <= 14.0:
            return False

        region_area = width * height
        image_area = image_width * image_height

        area_ratio = region_area / max(image_area, 1)

        if not 0.0005 <= area_ratio <= 0.08:
            return False

        region = binary[
            y : y + height,
            x : x + width,
        ]

        if region.size == 0:
            return False

        ink_density = float(
            np.count_nonzero(region)
        ) / float(region.size)

        return 0.03 <= ink_density <= 0.50

    @staticmethod
    def _normalized_bbox(
        *,
        x: int,
        y: int,
        width: int,
        height: int,
        image_width: int,
        image_height: int,
    ) -> NormalizedBoundingBox:
        horizontal_padding = max(
            4,
            round(width * 0.05),
        )
        vertical_padding = max(
            4,
            round(height * 0.20),
        )

        x0 = max(
            0,
            x - horizontal_padding,
        )
        y0 = max(
            0,
            y - vertical_padding,
        )

        x1 = min(
            image_width,
            x + width + horizontal_padding,
        )
        y1 = min(
            image_height,
            y + height + vertical_padding,
        )

        return NormalizedBoundingBox(
            x0=x0 / image_width,
            y0=y0 / image_height,
            x1=x1 / image_width,
            y1=y1 / image_height,
        )