"""Tests for independent sanitized-output verification."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO

import pymupdf
import pytest
from PIL import Image

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.redaction.engine import (
    PermanentRedactionEngine,
)
from mask_vault.modules.redaction.types import (
    RedactionRegion,
)
from mask_vault.modules.verification.types import (
    VerificationRegion,
)
from mask_vault.modules.verification.verifier import (
    SanitizedDocumentVerificationError,
    SanitizedDocumentVerifier,
)


def _pdf_fixture() -> tuple[
    bytes,
    NormalizedBoundingBox,
]:
    document = pymupdf.open()

    page = document.new_page(
        width=300,
        height=200,
    )

    page.insert_text(
        (30, 80),
        "SECRET VALUE",
    )

    rectangle = page.search_for(
        "SECRET VALUE"
    )[0]

    bbox = NormalizedBoundingBox(
        x0=rectangle.x0 / page.rect.width,
        y0=rectangle.y0 / page.rect.height,
        x1=rectangle.x1 / page.rect.width,
        y1=rectangle.y1 / page.rect.height,
    )

    content = document.tobytes()
    document.close()

    return content, bbox


def test_verifier_accepts_permanently_redacted_pdf() -> None:
    source, bbox = _pdf_fixture()

    sanitized = PermanentRedactionEngine().redact(
        content=source,
        media_type="application/pdf",
        regions=[
            RedactionRegion(
                page_number=1,
                bbox=bbox,
            )
        ],
    )

    result = SanitizedDocumentVerifier().verify(
        content=sanitized.content,
        media_type=sanitized.media_type,
        regions=[
            VerificationRegion(
                page_number=1,
                bbox=bbox,
            )
        ],
        expected_sha256_hex=sha256(
            sanitized.content
        ).hexdigest(),
        expected_byte_size=len(
            sanitized.content
        ),
        expected_page_count=1,
    )

    assert result.region_count == 1
    assert result.page_count == 1


def test_verifier_rejects_pdf_with_recoverable_text() -> None:
    source, bbox = _pdf_fixture()

    with pytest.raises(
        SanitizedDocumentVerificationError,
        match="Extractable text remains",
    ):
        SanitizedDocumentVerifier().verify(
            content=source,
            media_type="application/pdf",
            regions=[
                VerificationRegion(
                    page_number=1,
                    bbox=bbox,
                )
            ],
            expected_sha256_hex=sha256(
                source
            ).hexdigest(),
            expected_byte_size=len(
                source
            ),
            expected_page_count=1,
        )


def test_verifier_rejects_integrity_mismatch() -> None:
    source, _ = _pdf_fixture()

    with pytest.raises(
        SanitizedDocumentVerificationError,
        match="SHA-256",
    ):
        SanitizedDocumentVerifier().verify(
            content=source,
            media_type="application/pdf",
            regions=[],
            expected_sha256_hex="0" * 64,
            expected_byte_size=len(
                source
            ),
            expected_page_count=1,
        )


def test_verifier_accepts_redacted_image() -> None:
    source = Image.new(
        "RGB",
        (
            100,
            100,
        ),
        "white",
    )

    buffer = BytesIO()

    source.save(
        buffer,
        format="PNG",
    )

    bbox = NormalizedBoundingBox(
        x0=0.25,
        y0=0.25,
        x1=0.75,
        y1=0.75,
    )

    sanitized = PermanentRedactionEngine().redact(
        content=buffer.getvalue(),
        media_type="image/png",
        regions=[
            RedactionRegion(
                page_number=1,
                bbox=bbox,
            )
        ],
    )

    result = SanitizedDocumentVerifier().verify(
        content=sanitized.content,
        media_type=sanitized.media_type,
        regions=[
            VerificationRegion(
                page_number=1,
                bbox=bbox,
            )
        ],
        expected_sha256_hex=sha256(
            sanitized.content
        ).hexdigest(),
        expected_byte_size=len(
            sanitized.content
        ),
        expected_page_count=1,
    )

    assert result.region_count == 1


def test_verifier_rejects_image_without_visual_redaction() -> None:
    source = Image.new(
        "RGB",
        (
            100,
            100,
        ),
        "white",
    )

    buffer = BytesIO()

    source.save(
        buffer,
        format="PNG",
    )

    content = buffer.getvalue()

    with pytest.raises(
        SanitizedDocumentVerificationError,
        match="not visually obscured",
    ):
        SanitizedDocumentVerifier().verify(
            content=content,
            media_type="image/png",
            regions=[
                VerificationRegion(
                    page_number=1,
                    bbox=NormalizedBoundingBox(
                        x0=0.25,
                        y0=0.25,
                        x1=0.75,
                        y1=0.75,
                    ),
                )
            ],
            expected_sha256_hex=sha256(
                content
            ).hexdigest(),
            expected_byte_size=len(
                content
            ),
            expected_page_count=1,
        )


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_verifier_checks_displayed_coordinates_on_rotated_pdf(
    rotation: int,
) -> None:
    """Verify both text removal and the visible black redaction box."""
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

    sanitized = PermanentRedactionEngine().redact(
        content=content,
        media_type="application/pdf",
        regions=[RedactionRegion(page_number=1, bbox=bbox)],
    )
    check = SanitizedDocumentVerifier().verify(
        content=sanitized.content,
        media_type=sanitized.media_type,
        regions=[VerificationRegion(page_number=1, bbox=bbox)],
        expected_sha256_hex=sha256(sanitized.content).hexdigest(),
        expected_byte_size=len(sanitized.content),
        expected_page_count=1,
    )
    assert check.region_count == 1
