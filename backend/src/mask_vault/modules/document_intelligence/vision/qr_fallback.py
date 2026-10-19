"""Conservative QR recovery for document scans."""

from __future__ import annotations

from math import ceil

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

_Box = tuple[
    float,
    float,
    float,
    float,
]


def detect_qr_fallback(
    image: np.ndarray,
    *,
    page_number: int,
    document_type: object | None = None,
) -> list[VisualDetectionCandidate]:
    """Recover QR geometry without persisting or exposing QR payloads.

    OpenCV's QRCodeDetectorAruco is used for geometry recovery because it
    specialises in QR finder-pattern localisation. The previous generic
    contour-triplet heuristic was intentionally removed after document-level
    regression testing showed false QR regions on ordinary document content.

    Full-page localisation is attempted first. If that does not locate a QR,
    overlapping tiles are searched so small document QR codes are not lost
    because of page-scale resolution.
    """

    del document_type

    grayscale = _to_grayscale(image)

    if grayscale.size == 0:
        return []

    image_height, image_width = grayscale.shape[:2]

    boxes = _decoded_boxes(grayscale)

    aruco_boxes = _aruco_boxes(grayscale)

    boxes.extend(aruco_boxes)

    # If the full page did not yield geometry, search overlapping tiles.
    # This is particularly important for a small QR inside a full A4 page.
    if not boxes:
        boxes.extend(_tiled_aruco_boxes(grayscale))

    boxes = [
        box
        for box in boxes
        if _valid_box(
            box,
            image_width=image_width,
            image_height=image_height,
        )
    ]

    boxes = _deduplicate_boxes(boxes)

    return [
        _candidate_from_box(
            box,
            page_number=page_number,
            image_width=image_width,
            image_height=image_height,
        )
        for box in boxes
    ]


def _decoded_boxes(
    image: np.ndarray,
) -> list[_Box]:
    """Return geometry only when the standard detector actually decodes."""

    detector = cv2.QRCodeDetector()

    try:
        (
            payload,
            points,
            _,
        ) = detector.detectAndDecode(image)
    except cv2.error:
        return []

    if not payload or points is None:
        return []

    polygon = np.asarray(
        points,
        dtype=np.float32,
    ).reshape(
        -1,
        2,
    )

    box = _polygon_to_box(polygon)

    if box is None:
        return []

    # The decoded contents are intentionally discarded here.
    return [box]


def _aruco_boxes(
    image: np.ndarray,
) -> list[_Box]:
    """Locate QR geometry with OpenCV's specialised ArUco QR detector."""

    if not hasattr(
        cv2,
        "QRCodeDetectorAruco",
    ):
        return []

    detector = cv2.QRCodeDetectorAruco()

    try:
        (
            detected,
            points,
        ) = detector.detectMulti(image)
    except cv2.error:
        return []

    if not detected or points is None:
        return []

    polygons = np.asarray(
        points,
        dtype=np.float32,
    )

    if polygons.ndim == 2:
        polygons = polygons[
            np.newaxis,
            ...,
        ]

    output: list[_Box] = []

    for polygon in polygons:
        box = _polygon_to_box(
            polygon.reshape(
                -1,
                2,
            )
        )

        if box is not None:
            output.append(box)

    return output


def _tiled_aruco_boxes(
    image: np.ndarray,
) -> list[_Box]:
    """Locate small QR regions through overlapping page tiles."""

    image_height, image_width = image.shape[:2]

    output: list[_Box] = []

    for grid in (
        2,
        3,
        4,
    ):
        tile_width = ceil(image_width / grid)

        tile_height = ceil(image_height / grid)

        overlap_x = round(tile_width * 0.18)

        overlap_y = round(tile_height * 0.18)

        for row in range(grid):
            for column in range(grid):
                x0 = max(
                    0,
                    column * tile_width - overlap_x,
                )

                y0 = max(
                    0,
                    row * tile_height - overlap_y,
                )

                x1 = min(
                    image_width,
                    (column + 1) * tile_width + overlap_x,
                )

                y1 = min(
                    image_height,
                    (row + 1) * tile_height + overlap_y,
                )

                tile = image[
                    y0:y1,
                    x0:x1,
                ]

                if tile.size == 0:
                    continue

                for scale in (
                    1.0,
                    2.0,
                    3.0,
                ):
                    if scale == 1.0:
                        working = tile
                    else:
                        working = cv2.resize(
                            tile,
                            None,
                            fx=scale,
                            fy=scale,
                            interpolation=(cv2.INTER_CUBIC),
                        )

                    local_boxes = _aruco_boxes(working)

                    for local in local_boxes:
                        global_box = (
                            local[0] / scale + x0,
                            local[1] / scale + y0,
                            local[2] / scale + x0,
                            local[3] / scale + y0,
                        )

                        if not _valid_box(
                            global_box,
                            image_width=image_width,
                            image_height=image_height,
                        ):
                            continue

                        output.append(global_box)

    return output


def _polygon_to_box(
    polygon: np.ndarray,
) -> _Box | None:
    if polygon.shape[0] < 4:
        return None

    x0 = float(np.min(polygon[:, 0]))
    y0 = float(np.min(polygon[:, 1]))
    x1 = float(np.max(polygon[:, 0]))
    y1 = float(np.max(polygon[:, 1]))

    if x1 <= x0 or y1 <= y0:
        return None

    return (
        x0,
        y0,
        x1,
        y1,
    )


def _valid_box(
    box: _Box,
    *,
    image_width: int,
    image_height: int,
) -> bool:
    width = box[2] - box[0]

    height = box[3] - box[1]

    if width <= 0 or height <= 0:
        return False

    aspect_ratio = width / height

    if not (0.60 <= aspect_ratio <= 1.65):
        return False

    area_ratio = (
        width
        * height
        / max(
            1,
            image_width * image_height,
        )
    )

    return 0.00005 <= area_ratio <= 0.20


def _deduplicate_boxes(
    boxes: list[_Box],
) -> list[_Box]:
    output: list[_Box] = []

    for candidate in sorted(
        boxes,
        key=lambda item: (
            item[1],
            item[0],
            item[3],
            item[2],
        ),
    ):
        if any(
            _iou(
                candidate,
                existing,
            )
            >= 0.30
            for existing in output
        ):
            continue

        output.append(candidate)

    return output


def _iou(
    first: _Box,
    second: _Box,
) -> float:
    x0 = max(
        first[0],
        second[0],
    )
    y0 = max(
        first[1],
        second[1],
    )
    x1 = min(
        first[2],
        second[2],
    )
    y1 = min(
        first[3],
        second[3],
    )

    intersection = max(
        0.0,
        x1 - x0,
    ) * max(
        0.0,
        y1 - y0,
    )

    first_area = max(
        0.0,
        first[2] - first[0],
    ) * max(
        0.0,
        first[3] - first[1],
    )

    second_area = max(
        0.0,
        second[2] - second[0],
    ) * max(
        0.0,
        second[3] - second[1],
    )

    union = first_area + second_area - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def _candidate_from_box(
    box: _Box,
    *,
    page_number: int,
    image_width: int,
    image_height: int,
) -> VisualDetectionCandidate:
    box_width = box[2] - box[0]
    box_height = box[3] - box[1]

    padding = max(
        2.0,
        max(
            box_width,
            box_height,
        )
        * 0.025,
    )

    x0 = max(
        0.0,
        box[0] - padding,
    )
    y0 = max(
        0.0,
        box[1] - padding,
    )
    x1 = min(
        float(image_width),
        box[2] + padding,
    )
    y1 = min(
        float(image_height),
        box[3] + padding,
    )

    return VisualDetectionCandidate(
        region_type=(VisualRegionType.QR_CODE),
        page_number=page_number,
        bbox=NormalizedBoundingBox(
            x0=(x0 / image_width),
            y0=(y0 / image_height),
            x1=(x1 / image_width),
            y1=(y1 / image_height),
        ),
        confidence=0.96,
        source=(VisualDetectorSource.OPENCV_QR),
    )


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
