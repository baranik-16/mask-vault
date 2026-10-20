"""Local signature-region detection using conservative stroke analysis."""

from __future__ import annotations

import cv2
import numpy as np

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    TextGranularity,
)
from mask_vault.modules.document_intelligence.vision.types import (
    VisualDetectionCandidate,
    VisualDetectorSource,
    VisualRegionType,
)


class SignatureDetector:
    """Detect likely handwritten signature regions in document page images."""

    # Ordinary printed text rows on full-page documents are usually much
    # shorter than a handwritten signature region. These page-relative
    # thresholds prevent small words/text lines from being promoted to
    # signature candidates.
    _MIN_WIDTH_RATIO = 0.10
    _MIN_HEIGHT_RATIO = 0.025
    _MAX_WIDTH_RATIO = 0.70
    _MAX_HEIGHT_RATIO = 0.20

    def detect(
        self,
        image: np.ndarray,
        *,
        page_number: int,
    ) -> list[VisualDetectionCandidate]:
        if image.size == 0:
            return []

        image_height, image_width = image.shape[:2]

        if image_height <= 0 or image_width <= 0:
            return []

        grayscale = self._to_grayscale(image)

        binary = cv2.threshold(
            grayscale,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

        # Close nearby handwriting strokes into candidate regions.
        # The kernel remains deliberately small so separate printed
        # words are not aggressively merged into one large candidate.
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
                image_width=image_width,
                image_height=image_height,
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
                        image_width=image_width,
                        image_height=image_height,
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

    @classmethod
    def _looks_like_signature(
        cls,
        *,
        binary: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        image_width: int,
        image_height: int,
    ) -> bool:
        # Absolute thresholds still protect very small test images.
        minimum_width = max(
            40,
            round(image_width * cls._MIN_WIDTH_RATIO),
        )
        minimum_height = max(
            8,
            round(image_height * cls._MIN_HEIGHT_RATIO),
        )

        if width < minimum_width:
            return False

        if height < minimum_height:
            return False

        if height > image_height * cls._MAX_HEIGHT_RATIO:
            return False

        if width > image_width * cls._MAX_WIDTH_RATIO:
            return False

        aspect_ratio = width / max(height, 1)

        if not 1.8 <= aspect_ratio <= 14.0:
            return False

        region_area = width * height
        image_area = image_width * image_height

        area_ratio = region_area / max(image_area, 1)

        if not 0.001 <= area_ratio <= 0.08:
            return False

        region = binary[
            y : y + height,
            x : x + width,
        ]

        if region.size == 0:
            return False

        ink_pixels = int(np.count_nonzero(region))
        ink_density = ink_pixels / float(region.size)

        if not 0.03 <= ink_density <= 0.50:
            return False

        # Printed text normally consists of several similarly-sized
        # connected components aligned along one baseline. Handwritten
        # signatures tend to contain fewer, more irregular connected
        # strokes. Use that distinction as an additional rejection
        # criterion rather than relying on aspect ratio alone.
        component_count, _, stats, _ = (
            cv2.connectedComponentsWithStats(
                region,
                connectivity=8,
            )
        )

        if component_count <= 1:
            return False

        component_stats = stats[1:]

        area_floor = max(
            3,
            round(region_area * 0.002),
        )

        significant = component_stats[
            component_stats[:, cv2.CC_STAT_AREA] >= area_floor
        ]

        significant_count = len(significant)

        if significant_count == 0:
            return False

        # Dense printed text rows often contain many separate glyph
        # components. A region with this many components is much more
        # likely to be text than a signature.
        if significant_count > 24:
            return False

        if significant_count >= 4:
            component_heights = significant[
                :, cv2.CC_STAT_HEIGHT
            ].astype(float)

            component_bottoms = (
                significant[:, cv2.CC_STAT_TOP]
                + significant[:, cv2.CC_STAT_HEIGHT]
            ).astype(float)

            mean_height = max(
                float(np.mean(component_heights)),
                1.0,
            )

            height_variation = float(
                np.std(component_heights) / mean_height
            )

            baseline_spread = float(
                (
                    np.max(component_bottoms)
                    - np.min(component_bottoms)
                )
                / max(height, 1)
            )

            # Similar glyph height + common baseline is characteristic
            # of typeset text. Reject it as a signature candidate.
            if (
                height_variation <= 0.30
                and baseline_spread <= 0.25
            ):
                return False

        return True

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

def exclude_recognized_printed_text(
    image: np.ndarray,
    candidates: list[VisualDetectionCandidate],
    text_spans: list[ExtractedTextSpan],
) -> list[VisualDetectionCandidate]:
    """Reject signature candidates whose ink is explained by reliable OCR words.

    OpenCV stroke grouping alone can mistake printed headings and field labels
    for handwriting. Suppress only when OCR word rectangles cover at least 80%
    of the candidate's foreground ink. Otherwise preserve the candidate for
    normal human review and purpose-aware policy handling.
    """
    words = [
        span
        for span in text_spans
        if span.granularity is TextGranularity.WORD
        and span.confidence >= 0.85
        and any(character.isalnum() for character in span.text)
    ]
    if not words or not candidates or image.size == 0:
        return candidates

    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        return candidates

    grayscale = SignatureDetector._to_grayscale(image)
    foreground = cv2.threshold(
        grayscale, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    retained: list[VisualDetectionCandidate] = []

    for candidate in candidates:
        if candidate.region_type is not VisualRegionType.SIGNATURE:
            retained.append(candidate)
            continue

        box = candidate.bbox
        left = max(0, min(width, int(box.x0 * width)))
        top = max(0, min(height, int(box.y0 * height)))
        right = max(left, min(width, int(np.ceil(box.x1 * width))))
        bottom = max(top, min(height, int(np.ceil(box.y1 * height))))

        ink = foreground[top:bottom, left:right] > 0
        ink_pixels = int(np.count_nonzero(ink))
        if ink_pixels == 0:
            retained.append(candidate)
            continue

        recognized_mask = np.zeros(ink.shape, dtype=np.uint8)
        for word in words:
            word_box = word.bbox
            x0 = max(left, min(right, int(word_box.x0 * width)))
            y0 = max(top, min(bottom, int(word_box.y0 * height)))
            x1 = max(x0, min(right, int(np.ceil(word_box.x1 * width))))
            y1 = max(y0, min(bottom, int(np.ceil(word_box.y1 * height))))
            if x1 > x0 and y1 > y0:
                recognized_mask[y0 - top : y1 - top, x0 - left : x1 - left] = 1

        explained_ink = int(np.count_nonzero(ink & (recognized_mask > 0)))
        if explained_ink / ink_pixels < 0.80:
            retained.append(candidate)

    return retained
