"""PaddleOCR adapter with normalized page-relative coordinates."""

from __future__ import annotations

from importlib import import_module
from logging import getLogger
from typing import Any

import cv2
import numpy as np

from mask_vault.core.exceptions import AppError
from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    TextGranularity,
    TextSource,
)

logger = getLogger(__name__)


class PaddleOcrEngine:
    """CPU/GPU OCR adapter around PaddleOCR 3.x.

    The model pipeline is constructed once by the dependency provider and reused.
    Only raster bytes from the local/private Mask-Vault environment are passed to it.
    """

    def __init__(
        self,
        *,
        language: str,
        ocr_version: str,
        device: str,
        min_confidence: float,
    ) -> None:
        try:
            paddleocr_module = import_module("paddleocr")
            paddle_ocr_class = paddleocr_module.PaddleOCR
        except (ImportError, AttributeError) as exc:
            raise AppError(
                code="ocr_runtime_unavailable",
                message=(
                    "Local OCR runtime is not installed. Run scripts/install-ocr.ps1 "
                    "from the project root."
                ),
                status_code=503,
            ) from exc

        self._min_confidence = min_confidence
        try:
            self._pipeline: Any = paddle_ocr_class(
                lang=language,
                ocr_version=ocr_version,
                device=device,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        except Exception as exc:
            raise AppError(
                code="ocr_initialization_failed",
                message="The local OCR models could not be initialized.",
                status_code=503,
            ) from exc

    def recognize(self, image_bytes: bytes) -> list[ExtractedTextSpan]:
        """Run local OCR on one PNG/JPEG page and normalize bounding boxes."""

        array = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise AppError(
                code="ocr_image_decode_failed",
                message="A document page could not be decoded for OCR.",
                status_code=422,
            )

        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            raise AppError(
                code="ocr_image_invalid",
                message="A document page has invalid dimensions for OCR.",
                status_code=422,
            )

        try:
            results = self._pipeline.predict(image)
        except Exception as exc:
            raise AppError(
                code="ocr_inference_failed",
                message="Local OCR could not process a document page.",
                status_code=500,
            ) from exc

        spans: list[ExtractedTextSpan] = []
        for result in results:
            payload = _prediction_payload(result)
            spans.extend(
                parse_paddle_prediction(
                    payload,
                    width=width,
                    height=height,
                    min_confidence=self._min_confidence,
                )
            )

        logger.info("ocr_page_completed", extra={"recognized_span_count": len(spans)})
        return spans


def _prediction_payload(result: Any) -> dict[str, Any]:
    payload = getattr(result, "json", result)
    if callable(payload):
        payload = payload()
    if not isinstance(payload, dict):
        return {}
    nested = payload.get("res")
    if isinstance(nested, dict):
        return nested
    return payload


def parse_paddle_prediction(
    payload: dict[str, Any],
    *,
    width: int,
    height: int,
    min_confidence: float,
) -> list[ExtractedTextSpan]:
    """Convert PaddleOCR JSON-like output into Mask-Vault text spans."""

    texts = list(payload.get("rec_texts", []))
    scores = list(payload.get("rec_scores", []))
    boxes = list(payload.get("rec_boxes", []))

    count = min(len(texts), len(scores), len(boxes))
    output: list[ExtractedTextSpan] = []
    for index in range(count):
        text = str(texts[index]).strip()
        try:
            confidence = float(scores[index])
            raw_box = boxes[index]
            x0, y0, x1, y1 = (float(raw_box[i]) for i in range(4))
        except (TypeError, ValueError, IndexError):
            continue

        if not text or confidence < min_confidence:
            continue

        output.append(
            ExtractedTextSpan(
                text=text,
                bbox=NormalizedBoundingBox(
                    x0=_clamp(x0 / width),
                    y0=_clamp(y0 / height),
                    x1=_clamp(x1 / width),
                    y1=_clamp(y1 / height),
                ),
                confidence=_clamp(confidence),
                source=TextSource.OCR,
                granularity=TextGranularity.LINE,
            )
        )
    return output


def _clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)
