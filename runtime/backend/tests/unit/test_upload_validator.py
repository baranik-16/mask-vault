"""Tests for hostile/malformed upload rejection."""

from io import BytesIO

import pymupdf
import pytest
from fastapi import UploadFile
from PIL import Image
from starlette.datastructures import Headers

from mask_vault.core.config import Settings
from mask_vault.modules.ingestion.validator import DocumentUploadValidator, UploadValidationError


def _upload(filename: str, content_type: str, content: bytes) -> UploadFile:
    return UploadFile(
        filename=filename,
        file=BytesIO(content),
        headers=Headers({"content-type": content_type}),
    )


def _png_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (64, 64), "white").save(output, format="PNG")
    return output.getvalue()


def _pdf_bytes() -> bytes:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Synthetic test document")
    content = document.tobytes()
    document.close()
    return content


@pytest.mark.asyncio
async def test_accepts_parseable_pdf() -> None:
    validator = DocumentUploadValidator(Settings(environment="test"))
    result = await validator.validate(_upload("sample.pdf", "application/pdf", _pdf_bytes()))

    assert result.media_type == "application/pdf"
    assert result.file_extension == ".pdf"
    assert result.page_count == 1
    assert len(result.sha256_hex) == 64


@pytest.mark.asyncio
async def test_rejects_extension_spoofing() -> None:
    validator = DocumentUploadValidator(Settings(environment="test"))

    with pytest.raises(UploadValidationError) as exc_info:
        await validator.validate(_upload("not-really.pdf", "application/pdf", _png_bytes()))

    assert exc_info.value.code == "file_signature_mismatch"


@pytest.mark.asyncio
async def test_rejects_oversized_upload_before_parsing() -> None:
    validator = DocumentUploadValidator(Settings(environment="test", max_upload_bytes=8))

    with pytest.raises(UploadValidationError) as exc_info:
        await validator.validate(_upload("image.png", "image/png", _png_bytes()))

    assert exc_info.value.code == "file_too_large"
    assert exc_info.value.status_code == 413
