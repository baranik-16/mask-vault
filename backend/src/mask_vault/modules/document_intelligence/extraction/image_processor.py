"""Safe image normalization for OCR-ready page artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps


@dataclass(frozen=True, slots=True)
class NormalizedImage:
    """PNG page representation produced without persisting plaintext intermediate files."""

    content: bytes
    width: int
    height: int
    applied_rotation_degrees: float


class ImagePageNormalizer:
    """Normalize uploaded images while preserving document content.

    EXIF orientation is applied first. A conservative deskew correction is attempted only
    when a small, credible skew angle can be estimated from foreground pixels. This avoids
    aggressive transformations that could damage photographs or non-document imagery.
    """

    def __init__(self, *, max_deskew_degrees: float = 5.0) -> None:
        self._max_deskew_degrees = max_deskew_degrees

    def normalize(self, content: bytes) -> NormalizedImage:
        with Image.open(BytesIO(content)) as source:
            oriented = ImageOps.exif_transpose(source).convert("RGB")
            rgb = np.array(oriented)

        rotation = self._estimate_deskew(rgb)
        if abs(rotation) >= 0.25:
            rgb = self._rotate(rgb, rotation)

        output = Image.fromarray(rgb)
        buffer = BytesIO()
        output.save(buffer, format="PNG", optimize=True)
        width, height = output.size
        return NormalizedImage(
            content=buffer.getvalue(),
            width=width,
            height=height,
            applied_rotation_degrees=rotation,
        )

    def _estimate_deskew(self, rgb: NDArray[np.uint8]) -> float:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
        coordinates = np.column_stack(np.where(binary > 0))
        if coordinates.shape[0] < 200:
            return 0.0

        points = coordinates[:, ::-1].astype(np.float32)
        angle = float(cv2.minAreaRect(points)[-1])
        if angle < -45.0:
            angle = 90.0 + angle
        elif angle > 45.0:
            angle = angle - 90.0

        correction = -angle
        if abs(correction) > self._max_deskew_degrees:
            return 0.0
        return correction

    @staticmethod
    def _rotate(rgb: NDArray[np.uint8], degrees: float) -> NDArray[np.uint8]:
        height, width = rgb.shape[:2]
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, degrees, 1.0)
        rotated = cv2.warpAffine(
            rgb,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        return np.asarray(rotated, dtype=np.uint8)
