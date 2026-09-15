"""Local photograph-region detection using OpenCV face evidence."""

from __future__ import annotations

from pathlib import Path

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


class PhotographDetector:
    """Detect likely photograph regions using local face evidence."""

    def __init__(self) -> None:
        cv2_file = cv2.__file__

        if cv2_file is None:
            raise RuntimeError(
                "OpenCV installation path could not be resolved."
            )

        cascade_path = (
            Path(cv2_file).resolve().parent
            / "data"
            / "haarcascade_frontalface_default.xml"
        )

        classifier = cv2.CascadeClassifier(
            str(cascade_path)
        )

        if classifier.empty():
            raise RuntimeError(
                "OpenCV face detector could not be loaded."
            )

        self._classifier = classifier

    def detect(
        self,
        image: np.ndarray,
        *,
        page_number: int,
    ) -> list[VisualDetectionCandidate]:
        """Return conservative photograph candidates containing detected faces."""

        if image.size == 0:
            return []

        height, width = image.shape[:2]

        if height <= 0 or width <= 0:
            return []

        grayscale = self._to_grayscale(image)

        faces = self._classifier.detectMultiScale(
            grayscale,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        detections: list[VisualDetectionCandidate] = []

        for x, y, face_width, face_height in faces:
            bbox = self._expand_face_region(
                x=int(x),
                y=int(y),
                face_width=int(face_width),
                face_height=int(face_height),
                image_width=width,
                image_height=height,
            )

            detections.append(
                VisualDetectionCandidate(
                    region_type=VisualRegionType.PHOTOGRAPH,
                    page_number=page_number,
                    bbox=bbox,
                    confidence=0.85,
                    source=VisualDetectorSource.OPENCV_FACE,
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
    def _expand_face_region(
        *,
        x: int,
        y: int,
        face_width: int,
        face_height: int,
        image_width: int,
        image_height: int,
    ) -> NormalizedBoundingBox:
        """Expand a detected face into a conservative photograph region."""

        horizontal_padding = face_width * 0.75

        top_padding = face_height * 0.60
        bottom_padding = face_height * 1.40

        x0 = max(
            0.0,
            x - horizontal_padding,
        )
        y0 = max(
            0.0,
            y - top_padding,
        )

        x1 = min(
            float(image_width),
            x + face_width + horizontal_padding,
        )
        y1 = min(
            float(image_height),
            y + face_height + bottom_padding,
        )

        return NormalizedBoundingBox(
            x0=x0 / image_width,
            y0=y0 / image_height,
            x1=x1 / image_width,
            y1=y1 / image_height,
        )