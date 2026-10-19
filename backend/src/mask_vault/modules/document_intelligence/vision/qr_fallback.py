"""Conservative QR recovery for difficult document scans."""

from __future__ import annotations

from itertools import combinations
from math import hypot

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


def detect_qr_fallback(
    image: np.ndarray,
    *,
    page_number: int,
) -> list[VisualDetectionCandidate]:
    """Recover QR regions missed by the primary detector.

    Decoding is attempted at several scales/contrast variants. Undecoded
    geometry is accepted only when QR finder-pattern evidence is present.
    No decoded QR payload is returned or persisted.
    """

    if image.size == 0:
        return []

    grayscale = _to_grayscale(image)

    image_height, image_width = grayscale.shape[:2]

    variants = _variants(grayscale)

    candidates: list[VisualDetectionCandidate] = []

    for variant, scale in variants:
        detector = cv2.QRCodeDetector()

        candidates.extend(
            _decode_multi(
                detector,
                variant,
                scale=scale,
                original_width=image_width,
                original_height=image_height,
                page_number=page_number,
            )
        )

        candidates.extend(
            _decode_single(
                detector,
                variant,
                scale=scale,
                original_width=image_width,
                original_height=image_height,
                page_number=page_number,
            )
        )

    if not candidates:
        finder_bbox = _finder_triplet_bbox(grayscale)

        if finder_bbox is not None:
            (
                x0,
                y0,
                x1,
                y1,
            ) = finder_bbox

            candidates.append(
                _candidate(
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    image_width=image_width,
                    image_height=image_height,
                    page_number=page_number,
                    confidence=0.86,
                )
            )

    return _deduplicate(candidates)


def _to_grayscale(
    image: np.ndarray,
) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(
            np.uint8,
            copy=False,
        )

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY,
    )


def _variants(
    grayscale: np.ndarray,
) -> list[
    tuple[
        np.ndarray,
        float,
    ]
]:
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(
            8,
            8,
        ),
    )

    enhanced = clahe.apply(grayscale)

    adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7,
    )

    variants: list[
        tuple[
            np.ndarray,
            float,
        ]
    ] = [
        (
            grayscale,
            1.0,
        ),
        (
            enhanced,
            1.0,
        ),
        (
            adaptive,
            1.0,
        ),
    ]

    for scale in (
        1.5,
        2.0,
        3.0,
    ):
        variants.append(
            (
                cv2.resize(
                    enhanced,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_CUBIC,
                ),
                scale,
            )
        )

    return variants


def _decode_multi(
    detector: cv2.QRCodeDetector,
    image: np.ndarray,
    *,
    scale: float,
    original_width: int,
    original_height: int,
    page_number: int,
) -> list[VisualDetectionCandidate]:
    try:
        (
            detected,
            decoded_info,
            points,
            _,
        ) = detector.detectAndDecodeMulti(image)
    except cv2.error:
        return []

    if not detected or points is None:
        return []

    output: list[VisualDetectionCandidate] = []

    for index, polygon in enumerate(points):
        payload = decoded_info[index] if index < len(decoded_info) else ""

        if not payload and not _polygon_has_finders(
            image,
            polygon,
        ):
            continue

        output.append(
            _candidate_from_polygon(
                polygon,
                scale=scale,
                original_width=original_width,
                original_height=original_height,
                page_number=page_number,
                confidence=(0.98 if payload else 0.90),
            )
        )

    return output


def _decode_single(
    detector: cv2.QRCodeDetector,
    image: np.ndarray,
    *,
    scale: float,
    original_width: int,
    original_height: int,
    page_number: int,
) -> list[VisualDetectionCandidate]:
    try:
        (
            payload,
            points,
            _,
        ) = detector.detectAndDecode(image)
    except cv2.error:
        return []

    if points is None:
        return []

    polygon = np.asarray(
        points,
        dtype=np.float32,
    ).reshape(
        -1,
        2,
    )

    if not payload and not _polygon_has_finders(
        image,
        polygon,
    ):
        return []

    return [
        _candidate_from_polygon(
            polygon,
            scale=scale,
            original_width=original_width,
            original_height=original_height,
            page_number=page_number,
            confidence=(0.98 if payload else 0.90),
        )
    ]


def _candidate_from_polygon(
    polygon: np.ndarray,
    *,
    scale: float,
    original_width: int,
    original_height: int,
    page_number: int,
    confidence: float,
) -> VisualDetectionCandidate:
    points = np.asarray(
        polygon,
        dtype=np.float32,
    ).reshape(
        -1,
        2,
    )

    x0 = float(np.min(points[:, 0])) / scale

    y0 = float(np.min(points[:, 1])) / scale

    x1 = float(np.max(points[:, 0])) / scale

    y1 = float(np.max(points[:, 1])) / scale

    return _candidate(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        image_width=original_width,
        image_height=original_height,
        page_number=page_number,
        confidence=confidence,
    )


def _candidate(
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    image_width: int,
    image_height: int,
    page_number: int,
    confidence: float,
) -> VisualDetectionCandidate:
    padding = max(
        3.0,
        0.03
        * max(
            x1 - x0,
            y1 - y0,
        ),
    )

    x0 = max(
        0.0,
        x0 - padding,
    )
    y0 = max(
        0.0,
        y0 - padding,
    )
    x1 = min(
        float(image_width),
        x1 + padding,
    )
    y1 = min(
        float(image_height),
        y1 + padding,
    )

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
        source=VisualDetectorSource.OPENCV_QR,
    )


def _polygon_has_finders(
    image: np.ndarray,
    polygon: np.ndarray,
) -> bool:
    points = np.asarray(
        polygon,
        dtype=np.float32,
    ).reshape(
        -1,
        2,
    )

    x0 = max(
        0,
        int(np.min(points[:, 0])),
    )

    y0 = max(
        0,
        int(np.min(points[:, 1])),
    )

    x1 = min(
        image.shape[1],
        int(np.max(points[:, 0])) + 1,
    )

    y1 = min(
        image.shape[0],
        int(np.max(points[:, 1])) + 1,
    )

    if x1 <= x0 or y1 <= y0:
        return False

    region = image[
        y0:y1,
        x0:x1,
    ]

    return len(_finder_boxes(region)) >= 3


def _finder_triplet_bbox(
    image: np.ndarray,
) -> (
    tuple[
        float,
        float,
        float,
        float,
    ]
    | None
):
    boxes = _finder_boxes(image)

    if len(boxes) < 3:
        return None

    boxes = sorted(
        boxes,
        key=lambda item: item[2] * item[3],
        reverse=True,
    )[:24]

    best: (
        tuple[
            float,
            tuple[
                int,
                int,
                int,
                int,
            ],
            tuple[
                int,
                int,
                int,
                int,
            ],
            tuple[
                int,
                int,
                int,
                int,
            ],
        ]
        | None
    ) = None

    for first, second, third in combinations(
        boxes,
        3,
    ):
        sizes = [
            max(
                first[2],
                first[3],
            ),
            max(
                second[2],
                second[3],
            ),
            max(
                third[2],
                third[3],
            ),
        ]

        if min(sizes) <= 0 or max(sizes) / min(sizes) > 1.8:
            continue

        centers = [
            (
                box[0] + box[2] / 2.0,
                box[1] + box[3] / 2.0,
            )
            for box in (
                first,
                second,
                third,
            )
        ]

        distances = sorted(
            [
                hypot(
                    centers[0][0] - centers[1][0],
                    centers[0][1] - centers[1][1],
                ),
                hypot(
                    centers[0][0] - centers[2][0],
                    centers[0][1] - centers[2][1],
                ),
                hypot(
                    centers[1][0] - centers[2][0],
                    centers[1][1] - centers[2][1],
                ),
            ]
        )

        if distances[0] <= (min(sizes) * 1.5):
            continue

        hypotenuse_sq = distances[2] * distances[2]

        if hypotenuse_sq <= 0:
            continue

        right_angle_error = (
            abs((distances[0] * distances[0] + distances[1] * distances[1]) - hypotenuse_sq)
            / hypotenuse_sq
        )

        if right_angle_error > 0.35:
            continue

        if best is None or right_angle_error < best[0]:
            best = (
                right_angle_error,
                first,
                second,
                third,
            )

    if best is None:
        return None

    selected = best[1:]

    x0 = min(item[0] for item in selected)
    y0 = min(item[1] for item in selected)
    x1 = max(item[0] + item[2] for item in selected)
    y1 = max(item[1] + item[3] for item in selected)

    finder_size = max(
        max(
            item[2],
            item[3],
        )
        for item in selected
    )

    padding = round(finder_size * 0.20)

    return (
        max(
            0.0,
            float(x0 - padding),
        ),
        max(
            0.0,
            float(y0 - padding),
        ),
        min(
            float(image.shape[1]),
            float(x1 + padding),
        ),
        min(
            float(image.shape[0]),
            float(y1 + padding),
        ),
    )


def _finder_boxes(
    image: np.ndarray,
) -> list[
    tuple[
        int,
        int,
        int,
        int,
    ]
]:
    if image.size == 0:
        return []

    grayscale = _to_grayscale(image)

    blurred = cv2.GaussianBlur(
        grayscale,
        (
            3,
            3,
        ),
        0,
    )

    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        5,
    )

    contours, hierarchy = cv2.findContours(
        binary,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if hierarchy is None or not contours:
        return []

    tree = hierarchy[0]

    candidates: list[
        tuple[
            int,
            int,
            int,
            int,
        ]
    ] = []

    image_area = max(
        1,
        grayscale.shape[0] * grayscale.shape[1],
    )

    for index, contour in enumerate(contours):
        (
            x,
            y,
            width,
            height,
        ) = cv2.boundingRect(contour)

        if width < 10 or height < 10:
            continue

        aspect = width / max(
            height,
            1,
        )

        if not (0.72 <= aspect <= 1.28):
            continue

        area_ratio = width * height / image_area

        if not (0.00002 <= area_ratio <= 0.08):
            continue

        child_depth = 0
        child = int(tree[index][2])

        while child >= 0 and child_depth < 8:
            child_depth += 1
            child = int(tree[child][2])

        if child_depth < 2:
            continue

        candidates.append(
            (
                x,
                y,
                width,
                height,
            )
        )

    # Keep one outer box per finder centre.
    output: list[
        tuple[
            int,
            int,
            int,
            int,
        ]
    ] = []

    for candidate in sorted(
        candidates,
        key=lambda item: item[2] * item[3],
        reverse=True,
    ):
        (
            x,
            y,
            width,
            height,
        ) = candidate

        center_x = x + width / 2.0
        center_y = y + height / 2.0

        duplicate = False

        for existing in output:
            existing_center_x = existing[0] + existing[2] / 2.0
            existing_center_y = existing[1] + existing[3] / 2.0

            if hypot(
                center_x - existing_center_x,
                center_y - existing_center_y,
            ) <= (
                0.45
                * max(
                    width,
                    height,
                    existing[2],
                    existing[3],
                )
            ):
                duplicate = True
                break

        if not duplicate:
            output.append(candidate)

    return output


def _deduplicate(
    candidates: list[VisualDetectionCandidate],
) -> list[VisualDetectionCandidate]:
    ordered = sorted(
        candidates,
        key=lambda item: (
            -item.confidence,
            item.page_number,
            item.bbox.y0,
            item.bbox.x0,
        ),
    )

    output: list[VisualDetectionCandidate] = []

    for candidate in ordered:
        if any(
            _iou(
                candidate,
                existing,
            )
            >= 0.35
            for existing in output
        ):
            continue

        output.append(candidate)

    return output


def _iou(
    first: VisualDetectionCandidate,
    second: VisualDetectionCandidate,
) -> float:
    if first.page_number != second.page_number:
        return 0.0

    x0 = max(
        first.bbox.x0,
        second.bbox.x0,
    )
    y0 = max(
        first.bbox.y0,
        second.bbox.y0,
    )
    x1 = min(
        first.bbox.x1,
        second.bbox.x1,
    )
    y1 = min(
        first.bbox.y1,
        second.bbox.y1,
    )

    intersection = max(
        0.0,
        x1 - x0,
    ) * max(
        0.0,
        y1 - y0,
    )

    first_area = (first.bbox.x1 - first.bbox.x0) * (first.bbox.y1 - first.bbox.y0)

    second_area = (second.bbox.x1 - second.bbox.x0) * (second.bbox.y1 - second.bbox.y0)

    union = first_area + second_area - intersection

    if union <= 0:
        return 0.0

    return intersection / union
