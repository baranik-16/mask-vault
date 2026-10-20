"""PaddleOCR adapter with normalized page-relative coordinates."""

from __future__ import annotations

import math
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
            # PaddleOCR 3.x can provide token polygons in addition to line boxes.
            # Never invent character positions using proportional text widths.
            try:
                results = self._pipeline.predict(image, return_word_box=True)
            except KeyError as exc:
                # Some PaddleOCR 3.x builds raise this on blank images.
                if exc.args != ("text_word_region",):
                    raise
                logger.warning("ocr_word_boxes_unavailable_using_line_boxes")
                results = self._pipeline.predict(image, return_word_box=False)
            except TypeError as exc:
                if "return_word_box" not in str(exc):
                    raise
                logger.warning("ocr_word_box_option_unsupported_using_line_boxes")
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
    tokens_by_line = payload.get("text_word")
    # PaddleX's OCRResult.json serializes text_word_boxes (rectangles),
    # not the internal text_word_region polygons. Support both representations
    # without inferring positions from recognized text.
    regions_by_line = payload.get("text_word_boxes")
    if regions_by_line is None:
        regions_by_line = payload.get("text_word_region")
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
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            continue

        if isinstance(tokens_by_line, (list, tuple)) and isinstance(
            regions_by_line, (list, tuple)
        ) and index < len(tokens_by_line) and index < len(regions_by_line):
            refined = _validated_word_spans(
                text=text,
                tokens=tokens_by_line[index],
                regions=regions_by_line[index],
                line_box=(x0, y0, x1, y1),
                confidence=confidence,
                width=width,
                height=height,
            )
            if refined is not None:
                output.extend(refined)
                continue

        # Missing, malformed, or ambiguous word alignment: preserve the
        # original full line box. This avoids silently exposing the tail of
        # a sensitive value through guessed partial coordinates.
        output.append(
            ExtractedTextSpan(
                text=text,
                bbox=_normalized_box((x0, y0, x1, y1), width, height),
                confidence=_clamp(confidence),
                source=TextSource.OCR,
                granularity=TextGranularity.LINE,
            )
        )
    return output


def _validated_word_spans(
    *,
    text: str,
    tokens: Any,
    regions: Any,
    line_box: tuple[float, float, float, float],
    confidence: float,
    width: int,
    height: int,
) -> list[ExtractedTextSpan] | None:
    """Align OCR token polygons with complete, whitespace-delimited text words.

    PaddleOCR word regions often omit spaces and punctuation such as the
    colon in ``Payment Reference:``. Recover the *exact* recognized text from
    rec_texts, using only actual OCR-supplied polygons for geometry.
    Ambiguity must fall back to the complete OCR line, never guessed boxes.
    """
    if not isinstance(tokens, (list, tuple)) or not isinstance(regions, (list, tuple)):
        return None
    if not tokens or len(tokens) != len(regions):
        return None
    if any(not isinstance(token, str) or not token for token in tokens):
        return None

    # The native tokenizer may omit non-word separators entirely. Compare
    # semantic characters in their original order, without assuming that the
    # tokenizer returns literal spaces or line punctuation.
    def letters(value: str) -> str:
        return "".join(character.casefold() for character in value if character.isalnum())

    words = text.split()
    if not words or any(not letters(word) for word in words):
        return None
    significant_tokens = [
        (index, letters(token)) for index, token in enumerate(tokens)
        if letters(token)
    ]
    if not significant_tokens:
        return None
    if "".join(token for _, token in significant_tokens) != letters(text):
        return None

    # Character-level tokens can be grouped into complete words when their
    # full significant-character sequence matches the recognizer text exactly.
    # Word boundaries come from rec_texts, never estimated image widths.

    groups: list[list[int]] = []
    token_cursor = 0
    for word in words:
        target = letters(word)
        accumulated = ""
        members: list[int] = []
        while accumulated != target and token_cursor < len(significant_tokens):
            index, piece = significant_tokens[token_cursor]
            token_cursor += 1
            accumulated += piece
            members.append(index)
            if not target.startswith(accumulated):
                return None
        if accumulated != target or not members:
            return None
        groups.append(members)
    if token_cursor != len(significant_tokens):
        return None

    result: list[ExtractedTextSpan] = []
    left, top, right, bottom = line_box
    tolerance = max(2.0, 0.10 * (bottom - top))
    for word, members in zip(words, groups, strict=True):
        boxes: list[tuple[float, float, float, float]] = []
        for index in members:
            region = regions[index]
            if not isinstance(region, (list, tuple)) or len(region) != 4:
                return None
            try:
                if all(isinstance(value, (int, float)) for value in region):
                    # The public PaddleX JSON result supplies [x0, y0, x1, y1].
                    box = (
                        float(region[0]),
                        float(region[1]),
                        float(region[2]),
                        float(region[3]),
                    )
                else:
                    # Also accept unsaved/internal four-point OCR polygons.
                    xs = [float(point[0]) for point in region]
                    ys = [float(point[1]) for point in region]
                    box = (min(xs), min(ys), max(xs), max(ys))
            except (TypeError, ValueError, IndexError):
                return None
            if not all(math.isfinite(value) for value in box):
                return None
            if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                return None
            if box[0] >= box[2] or box[1] >= box[3]:
                return None
            if (
                box[0] < left - tolerance
                or box[2] > right + tolerance
                or box[1] < top - tolerance
                or box[3] > bottom + tolerance
            ):
                return None
            boxes.append(box)

        # PaddleX character/word rectangles may be extremely thin vertically
        # even when the full text is legible within the parent recognition
        # line. Keep the native word's horizontal bounds, but inherit the
        # full trusted OCR line height. The vertical enlargement is essential
        # for physically covering glyphs; it does not cover adjacent labels.
        # All child boxes were validated against this parent line above.
        united = (
            min(box[0] for box in boxes),
            top,
            max(box[2] for box in boxes),
            bottom,
        )
        result.append(
            ExtractedTextSpan(
                text=word,
                bbox=_normalized_box(united, width, height),
                confidence=_clamp(confidence),
                source=TextSource.OCR,
                granularity=TextGranularity.WORD,
            )
        )
    return result

def _normalized_box(
    box: tuple[float, float, float, float], width: int, height: int
) -> NormalizedBoundingBox:
    x0, y0, x1, y1 = box
    return NormalizedBoundingBox(
        x0=_clamp(x0 / width),
        y0=_clamp(y0 / height),
        x1=_clamp(x1 / width),
        y1=_clamp(y1 / height),
    )


def _clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)
