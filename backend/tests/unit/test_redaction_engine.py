"""Unit tests for irreversible document redaction."""

from io import BytesIO

import pymupdf
import pytest
from PIL import Image

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.redaction.engine import (
    PermanentRedactionEngine,
    PermanentRedactionError,
)
from mask_vault.modules.redaction.types import RedactionRegion


def _normalized_pdf_rect(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
) -> NormalizedBoundingBox:
    return NormalizedBoundingBox(
        x0=rect.x0 / page.rect.width,
        y0=rect.y0 / page.rect.height,
        x1=rect.x1 / page.rect.width,
        y1=rect.y1 / page.rect.height,
    )


def test_pdf_redaction_removes_underlying_text() -> None:
    source = pymupdf.open()
    page = source.new_page(
        width=300,
        height=200,
    )

    page.insert_text(
        (30, 60),
        "SECRET Alice Example",
    )
    page.insert_text(
        (30, 120),
        "VISIBLE public line",
    )

    secret_rectangles = page.search_for(
        "SECRET Alice Example"
    )

    assert len(secret_rectangles) == 1

    region = RedactionRegion(
        page_number=1,
        bbox=_normalized_pdf_rect(
            page,
            secret_rectangles[0],
        ),
    )

    source_bytes = source.tobytes()
    source.close()

    result = PermanentRedactionEngine().redact(
        content=source_bytes,
        media_type="application/pdf",
        regions=[region],
    )

    sanitized = pymupdf.open(
        stream=result.content,
        filetype="pdf",
    )

    try:
        sanitized_text = sanitized[0].get_text()
    finally:
        sanitized.close()

    assert "SECRET" not in sanitized_text
    assert "Alice Example" not in sanitized_text
    assert "VISIBLE public line" in sanitized_text
    assert result.redaction_count == 1
    assert result.media_type == "application/pdf"


def test_image_redaction_replaces_pixels_and_drops_metadata() -> None:
    source = Image.new(
        "RGB",
        (100, 100),
        (255, 255, 255),
    )

    source_buffer = BytesIO()

    source.save(
        source_buffer,
        format="JPEG",
        exif=b"Exif\x00\x00",
    )
    source.close()

    region = RedactionRegion(
        page_number=1,
        bbox=NormalizedBoundingBox(
            x0=0.25,
            y0=0.25,
            x1=0.75,
            y1=0.75,
        ),
    )

    result = PermanentRedactionEngine(
        padding_ratio=0.0,
    ).redact(
        content=source_buffer.getvalue(),
        media_type="image/jpeg",
        regions=[region],
    )

    sanitized = Image.open(
        BytesIO(result.content)
    )

    try:
        assert sanitized.convert("RGB").getpixel(
            (50, 50)
        ) == (0, 0, 0)

        outside_pixel = sanitized.convert("RGB").getpixel(
            (5, 5)
        )

        assert all(
            channel >= 245
            for channel in outside_pixel
        )

        assert "exif" not in sanitized.info
    finally:
        sanitized.close()

    assert result.redaction_count == 1
    assert result.media_type == "image/jpeg"


def test_image_rejects_nonexistent_page() -> None:
    image = Image.new(
        "RGB",
        (20, 20),
        (255, 255, 255),
    )

    buffer = BytesIO()
    image.save(
        buffer,
        format="PNG",
    )
    image.close()

    region = RedactionRegion(
        page_number=2,
        bbox=NormalizedBoundingBox(
            x0=0.1,
            y0=0.1,
            x1=0.5,
            y1=0.5,
        ),
    )

    with pytest.raises(
        PermanentRedactionError,
        match="page 1",
    ):
        PermanentRedactionEngine().redact(
            content=buffer.getvalue(),
            media_type="image/png",
            regions=[region],
        )


def test_unsupported_media_type_is_rejected() -> None:
    with pytest.raises(
        PermanentRedactionError,
        match="unsupported",
    ):
        PermanentRedactionEngine().redact(
            content=b"content",
            media_type="text/plain",
            regions=[],
        )


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_pdf_redaction_uses_displayed_page_coordinates(rotation: int) -> None:
    """A display-space bbox must redact the intended text on rotated PDFs."""
    source = pymupdf.open()
    page = source.new_page(width=320, height=220)
    page.insert_text((38, 60), "ROTATION SECRET 6382", fontsize=11)
    page.insert_text((38, 175), "PUBLIC CONTENT REMAINS", fontsize=11)
    page.set_rotation(rotation)
    target = page.search_for("ROTATION SECRET 6382")[0]
    displayed = target * page.rotation_matrix
    frame = page.rect
    bbox = NormalizedBoundingBox(
        x0=(displayed.x0 - frame.x0) / frame.width,
        y0=(displayed.y0 - frame.y0) / frame.height,
        x1=(displayed.x1 - frame.x0) / frame.width,
        y1=(displayed.y1 - frame.y0) / frame.height,
    )
    content = source.tobytes()
    source.close()

    result = PermanentRedactionEngine().redact(
        content=content,
        media_type="application/pdf",
        regions=[RedactionRegion(page_number=1, bbox=bbox)],
    )
    redacted = pymupdf.open(stream=result.content, filetype="pdf")
    try:
        text = redacted[0].get_text()
        assert "ROTATION SECRET 6382" not in text
        assert "PUBLIC CONTENT REMAINS" in text
    finally:
        redacted.close()
