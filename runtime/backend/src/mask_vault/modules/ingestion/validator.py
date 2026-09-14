"""Defensive validation of untrusted PDF/JPEG/PNG uploads."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import ClassVar

import pymupdf
from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from mask_vault.core.config import Settings
from mask_vault.core.exceptions import AppError

_PDF_MAGIC = b"%PDF-"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
_READ_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ValidatedUpload:
    """Normalized, bounded upload retained only in memory during ingestion."""

    content: bytes
    media_type: str
    file_extension: str
    byte_size: int
    page_count: int
    sha256_hex: str


class UploadValidationError(AppError):
    """Raised when an untrusted upload violates the ingestion contract."""

    def __init__(self, *, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(code=code, message=message, status_code=status_code)


class DocumentUploadValidator:
    """Validate file size, extension, signature, MIME consistency, and parseability."""

    _media_by_extension: ClassVar[dict[str, str]] = {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
    }

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def validate(self, upload: UploadFile) -> ValidatedUpload:
        """Read a bounded upload into memory and validate its actual file format."""

        filename = upload.filename or ""
        extension = Path(filename).suffix.lower()
        if extension not in self._media_by_extension:
            raise UploadValidationError(
                code="unsupported_file_extension",
                message="Only PDF, JPEG, and PNG documents are supported.",
            )

        content = await self._read_bounded(upload)
        if not content:
            raise UploadValidationError(code="empty_file", message="The uploaded file is empty.")

        detected_media_type, canonical_extension = self._detect_format(content)
        expected_media_type = self._media_by_extension[extension]
        if detected_media_type != expected_media_type:
            raise UploadValidationError(
                code="file_signature_mismatch",
                message="The file contents do not match the supplied file extension.",
            )

        if upload.content_type not in {
            None,
            "",
            "application/octet-stream",
            detected_media_type,
            "image/jpg" if detected_media_type == "image/jpeg" else detected_media_type,
        }:
            raise UploadValidationError(
                code="mime_type_mismatch",
                message="The browser-reported file type does not match the uploaded document.",
            )

        page_count = self._validate_parseability(content, detected_media_type)

        return ValidatedUpload(
            content=content,
            media_type=detected_media_type,
            file_extension=canonical_extension,
            byte_size=len(content),
            page_count=page_count,
            sha256_hex=sha256(content).hexdigest(),
        )

    async def _read_bounded(self, upload: UploadFile) -> bytes:
        buffer = bytearray()

        while True:
            chunk = await upload.read(_READ_CHUNK_BYTES)
            if not chunk:
                break

            if len(buffer) + len(chunk) > self._settings.max_upload_bytes:
                raise UploadValidationError(
                    code="file_too_large",
                    message=(
                        "The document exceeds the "
                        f"{self._settings.max_upload_bytes // (1024 * 1024)} MB upload limit."
                    ),
                    status_code=413,
                )
            buffer.extend(chunk)

        return bytes(buffer)

    def _detect_format(self, content: bytes) -> tuple[str, str]:
        if content.startswith(_PDF_MAGIC):
            return "application/pdf", ".pdf"
        if content.startswith(_PNG_MAGIC):
            return "image/png", ".png"
        if content.startswith(_JPEG_MAGIC):
            return "image/jpeg", ".jpg"

        raise UploadValidationError(
            code="unsupported_file_signature",
            message="The uploaded bytes are not a supported PDF, JPEG, or PNG document.",
        )

    def _validate_parseability(self, content: bytes, media_type: str) -> int:
        if media_type == "application/pdf":
            return self._validate_pdf(content)
        return self._validate_image(content, media_type)

    def _validate_pdf(self, content: bytes) -> int:
        try:
            document = pymupdf.open(stream=content, filetype="pdf")
        except Exception as exc:
            raise UploadValidationError(
                code="invalid_pdf",
                message="The PDF cannot be parsed safely.",
            ) from exc

        try:
            if document.needs_pass:
                raise UploadValidationError(
                    code="password_protected_pdf",
                    message="Password-protected PDFs are not supported in the current workflow.",
                )

            page_count = int(document.page_count)
            if page_count < 1:
                raise UploadValidationError(
                    code="empty_pdf",
                    message="The PDF contains no pages.",
                )
            if page_count > self._settings.max_pdf_pages:
                raise UploadValidationError(
                    code="too_many_pdf_pages",
                    message=f"PDFs are limited to {self._settings.max_pdf_pages} pages.",
                )
            return page_count
        finally:
            document.close()

    def _validate_image(self, content: bytes, media_type: str) -> int:
        expected_format = "PNG" if media_type == "image/png" else "JPEG"
        try:
            with Image.open(BytesIO(content)) as image:
                if image.format != expected_format:
                    raise UploadValidationError(
                        code="image_format_mismatch",
                        message="The decoded image format does not match the file signature.",
                    )
                width, height = image.size
                if width <= 0 or height <= 0:
                    raise UploadValidationError(
                        code="invalid_image_dimensions",
                        message="The image dimensions are invalid.",
                    )
                if width * height > self._settings.max_image_pixels:
                    raise UploadValidationError(
                        code="image_too_large",
                        message="The image pixel dimensions exceed the safe processing limit.",
                    )
                image.verify()
        except UploadValidationError:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise UploadValidationError(
                code="invalid_image",
                message="The image cannot be decoded safely.",
            ) from exc

        return 1
