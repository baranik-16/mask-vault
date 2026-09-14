"""Tests for native PDF coordinate extraction and raster fallback selection."""

from io import BytesIO

import pymupdf
from PIL import Image

from mask_vault.modules.document_intelligence.extraction.pdf_extractor import PdfCoordinateExtractor
from mask_vault.modules.document_intelligence.extraction.types import PageContentKind


def _png_bytes() -> bytes:
    image = Image.new("RGB", (600, 800), "white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _digital_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((72, 96), "Account Holder Example Person", fontsize=12)
    page.insert_text((72, 124), "Account Number 1234567890", fontsize=12)
    content = document.tobytes()
    document.close()
    return content


def _scanned_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=_png_bytes())
    content = document.tobytes()
    document.close()
    return content


def test_extracts_native_words_with_normalized_coordinates() -> None:
    result = PdfCoordinateExtractor().extract(_digital_pdf())

    assert len(result.pages) == 1
    page = result.pages[0]
    assert page.content_kind is PageContentKind.NATIVE_TEXT
    assert page.render_required is False
    assert len(result.rendered_pages) == 0
    assert {word.text for word in page.text_spans} >= {"Account", "Holder", "1234567890"}
    assert all(0 <= word.bbox.x0 <= word.bbox.x1 <= 1 for word in page.text_spans)
    assert all(0 <= word.bbox.y0 <= word.bbox.y1 <= 1 for word in page.text_spans)


def test_renders_image_only_pdf_for_later_ocr() -> None:
    result = PdfCoordinateExtractor().extract(_scanned_pdf())

    assert len(result.pages) == 1
    page = result.pages[0]
    assert page.content_kind is PageContentKind.IMAGE_ONLY
    assert page.render_required is True
    assert page.text_spans == []
    assert page.image_coverage_ratio > 0.95
    assert len(result.rendered_pages) == 1
    assert result.rendered_pages[0].content.startswith(b"\x89PNG")
