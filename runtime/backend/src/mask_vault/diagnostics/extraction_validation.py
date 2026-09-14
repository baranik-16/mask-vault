"""Generate a small synthetic extraction validation report for engineering checks."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from time import perf_counter

import pymupdf
from PIL import Image

from mask_vault.modules.document_intelligence.extraction.pdf_extractor import PdfCoordinateExtractor
from mask_vault.modules.document_intelligence.extraction.types import PageContentKind

_EXPECTED_WORDS = {
    "Account",
    "Holder",
    "Example",
    "Person",
    "Reference",
    "1234567890",
}


def _digital_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((72, 96), "Account Holder Example Person", fontsize=12)
    page.insert_text((72, 124), "Reference 1234567890", fontsize=12)
    content = bytes(document.tobytes())
    document.close()
    return content


def _scanned_pdf() -> bytes:
    image = Image.new("RGB", (600, 800), "white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=buffer.getvalue())
    content = bytes(document.tobytes())
    document.close()
    return content


def main() -> None:
    extractor = PdfCoordinateExtractor()
    started = perf_counter()
    native = extractor.extract(_digital_pdf())
    scanned = extractor.extract(_scanned_pdf())
    elapsed_ms = max(1, round((perf_counter() - started) * 1000))

    extracted_words = {word.text for word in native.pages[0].text_spans}
    exact_word_recall = len(_EXPECTED_WORDS & extracted_words) / len(_EXPECTED_WORDS)
    all_boxes_valid = all(
        0 <= word.bbox.x0 <= word.bbox.x1 <= 1
        and 0 <= word.bbox.y0 <= word.bbox.y1 <= 1
        for word in native.pages[0].text_spans
    )

    report = {
        "dataset": "synthetic_internal_smoke_set",
        "samples": 2,
        "native_word_exact_recall": round(exact_word_recall, 4),
        "normalized_bbox_validity_rate": 1.0 if all_boxes_valid else 0.0,
        "native_page_classification_correct": (
            native.pages[0].content_kind is PageContentKind.NATIVE_TEXT
        ),
        "image_only_page_classification_correct": (
            scanned.pages[0].content_kind is PageContentKind.IMAGE_ONLY
        ),
        "image_only_render_created": len(scanned.rendered_pages) == 1,
        "elapsed_ms": elapsed_ms,
        "scope_note": (
            "Synthetic engineering smoke validation only; this is not a real-world OCR or "
            "PII-detection performance claim."
        ),
    }

    output = Path("../runtime/diagnostics/extraction_validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {output.resolve()}")


if __name__ == "__main__":
    main()
