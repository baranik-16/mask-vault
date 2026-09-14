"""Internal OCR quality validation on a controlled synthetic image."""

from __future__ import annotations

import argparse
import json
import re
from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from mask_vault.core.config import get_settings
from mask_vault.modules.document_intelligence.ocr.dependencies import get_ocr_engine

_GROUND_TRUTH_LINES = [
    "NORTHSTAR DEMO BANK",
    "Account Holder Alex Morgan",
    "Account Number 4587 2196 0341",
    "Registered Address 24 Cedar Lane Riverton RV4 8QJ",
    "Customer ID CUST-784219",
    "Statement Reference NST-2026-08-458721",
]


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    windows_font = Path(r"C:\Windows\Fonts\arial.ttf")
    if windows_font.exists():
        return ImageFont.truetype(str(windows_font), size=size)

    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def _synthetic_page() -> bytes:
    image = Image.new("RGB", (1600, 1100), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font(42)
    body_font = _font(30)

    y = 80
    for index, line in enumerate(_GROUND_TRUTH_LINES):
        draw.text((90, y), line, fill="black", font=title_font if index == 0 else body_font)
        y += 120

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for i, left_item in enumerate(left, start=1):
        current = [i]
        for j, right_item in enumerate(right, start=1):
            substitution = previous[j - 1] + (left_item != right_item)
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            current.append(min(substitution, insertion, deletion))
        previous = current
    return previous[-1]


def _cer(reference: str, hypothesis: str) -> float:
    reference_chars = list(reference)
    hypothesis_chars = list(hypothesis)
    return _edit_distance(reference_chars, hypothesis_chars) / max(len(reference_chars), 1)


def _wer(reference: str, hypothesis: str) -> float:
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    return _edit_distance(reference_words, hypothesis_words) / max(len(reference_words), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../runtime/diagnostics/ocr_validation.json"),
    )
    args = parser.parse_args()

    settings = get_settings()
    engine = get_ocr_engine()
    image = _synthetic_page()

    first_started = perf_counter()
    first_spans = engine.recognize(image)
    first_inference_ms = max(1, round((perf_counter() - first_started) * 1000))

    warm_started = perf_counter()
    spans = engine.recognize(image)
    warm_inference_ms = max(1, round((perf_counter() - warm_started) * 1000))

    reference = _normalize(" ".join(_GROUND_TRUTH_LINES))
    hypothesis = _normalize(" ".join(span.text for span in spans))

    payload = {
        "dataset": "synthetic_internal_ocr_smoke_set",
        "engine": "PaddleOCR",
        "ocr_version": settings.ocr_version,
        "language": settings.ocr_language,
        "recognized_span_count": len(spans),
        "character_error_rate": round(_cer(reference, hypothesis), 6),
        "word_error_rate": round(_wer(reference, hypothesis), 6),
        "average_confidence": (
            round(sum(span.confidence for span in spans) / len(spans), 6)
            if spans
            else None
        ),
        "first_inference_ms": first_inference_ms,
        "warm_inference_ms": warm_inference_ms,
        "first_recognized_span_count": len(first_spans),
        "scope_note": (
            "Controlled synthetic engineering validation only; these figures are not "
            "real-world OCR performance claims."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
