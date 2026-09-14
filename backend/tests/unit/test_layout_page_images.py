"""Tests for local LayoutLMv3 page rendering."""

import pymupdf

from mask_vault.modules.document_intelligence.layout.page_images import (
    _render_pdf_pages,
)


def _build_pdf() -> bytes:
    document = pymupdf.open()

    first = document.new_page(
        width=595,
        height=842,
    )

    first.insert_text(
        (72, 72),
        "Page one",
    )

    second = document.new_page(
        width=595,
        height=842,
    )

    second.insert_text(
        (72, 72),
        "Page two",
    )

    content = document.tobytes()

    document.close()

    return content


def test_renders_only_requested_pdf_pages() -> None:
    images = _render_pdf_pages(
        source=_build_pdf(),
        page_numbers={
            2,
        },
        dpi=150,
    )

    try:
        assert set(images) == {
            2,
        }

        image = images[2]

        assert image.mode == "RGB"
        assert image.width > 0
        assert image.height > 0

    finally:
        for image in images.values():
            image.close()


def test_rejects_invalid_pdf_page_number() -> None:
    try:
        _render_pdf_pages(
            source=_build_pdf(),
            page_numbers={
                3,
            },
            dpi=150,
        )

    except ValueError as exc:
        assert "outside the PDF page range" in str(exc)

    else:
        raise AssertionError("Expected invalid page number to fail.")
