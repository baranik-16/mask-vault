"""Independent verification for permanently sanitized documents."""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
from io import BytesIO
from math import ceil, floor

import pymupdf
from PIL import Image, ImageOps, UnidentifiedImageError

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.verification.types import (
    VerificationRegion,
    VerificationResult,
)


class SanitizedDocumentVerificationError(
    RuntimeError
):
    """Raised when sanitized output fails an independent check."""


class SanitizedDocumentVerifier:
    """Verify protected output independently of the redaction engine."""

    _PDF_MEDIA_TYPE = "application/pdf"

    _IMAGE_MEDIA_TYPES = frozenset(
        {
            "image/jpeg",
            "image/jpg",
            "image/png",
        }
    )

    def __init__(
        self,
        *,
        dark_channel_threshold: int = 32,
        minimum_dark_ratio: float = 0.95,
    ) -> None:
        if not 0 <= dark_channel_threshold <= 255:
            raise ValueError(
                "dark_channel_threshold must be between 0 and 255"
            )

        if not 0.0 <= minimum_dark_ratio <= 1.0:
            raise ValueError(
                "minimum_dark_ratio must be between 0 and 1"
            )

        self._dark_channel_threshold = (
            dark_channel_threshold
        )
        self._minimum_dark_ratio = (
            minimum_dark_ratio
        )

    def verify(
        self,
        *,
        content: bytes,
        media_type: str,
        regions: Sequence[
            VerificationRegion
        ],
        expected_sha256_hex: str,
        expected_byte_size: int,
        expected_page_count: int | None,
    ) -> VerificationResult:
        """Fail closed unless integrity and sanitization checks pass."""

        if not content:
            raise SanitizedDocumentVerificationError(
                "Sanitized document is empty."
            )

        if len(content) != expected_byte_size:
            raise SanitizedDocumentVerificationError(
                "Sanitized artifact byte size does not match metadata."
            )

        digest = sha256(
            content
        ).hexdigest()

        if digest != expected_sha256_hex:
            raise SanitizedDocumentVerificationError(
                "Sanitized artifact SHA-256 does not match metadata."
            )

        normalized_media_type = (
            media_type.strip().lower()
        )

        if (
            normalized_media_type
            == self._PDF_MEDIA_TYPE
        ):
            page_count = self._verify_pdf(
                content=content,
                regions=regions,
                expected_page_count=expected_page_count,
            )

        elif (
            normalized_media_type
            in self._IMAGE_MEDIA_TYPES
        ):
            page_count = self._verify_image(
                content=content,
                regions=regions,
                expected_page_count=expected_page_count,
            )

        else:
            raise SanitizedDocumentVerificationError(
                "Unsupported sanitized document media type."
            )

        return VerificationResult(
            media_type=normalized_media_type,
            page_count=page_count,
            region_count=len(
                regions
            ),
            sha256_hex=digest,
            byte_size=len(
                content
            ),
        )

    def _verify_pdf(
        self,
        *,
        content: bytes,
        regions: Sequence[
            VerificationRegion
        ],
        expected_page_count: int | None,
    ) -> int:
        try:
            document = pymupdf.open(
                stream=content,
                filetype="pdf",
            )
        except Exception as exc:
            raise SanitizedDocumentVerificationError(
                "Sanitized PDF cannot be opened."
            ) from exc

        try:
            page_count = document.page_count

            self._verify_page_count(
                actual=page_count,
                expected=expected_page_count,
            )

            for region in regions:
                if (
                    region.page_number
                    > page_count
                ):
                    raise SanitizedDocumentVerificationError(
                        "Verification region references "
                        "a missing PDF page."
                    )

                page = document[
                    region.page_number - 1
                ]

                rectangle = (
                    self._pdf_rectangle(
                        page=page,
                        bbox=region.bbox,
                    )
                )

                remaining_text = (
                    page.get_textbox(
                        rectangle
                    ).strip()
                )

                if remaining_text:
                    raise SanitizedDocumentVerificationError(
                        "Extractable text remains inside "
                        "an approved redaction region."
                    )

                pixmap = page.get_pixmap(
                    matrix=pymupdf.Matrix(
                        2.0,
                        2.0,
                    ),
                    # Rendering is in displayed-page coordinates.
                    clip=rectangle * page.rotation_matrix,
                    alpha=False,
                )

                if (
                    self._pixmap_dark_ratio(
                        pixmap
                    )
                    < self._minimum_dark_ratio
                ):
                    raise SanitizedDocumentVerificationError(
                        "An approved PDF redaction region "
                        "is not visually obscured."
                    )

            return int(page_count)

        finally:
            document.close()

    def _verify_image(
        self,
        *,
        content: bytes,
        regions: Sequence[
            VerificationRegion
        ],
        expected_page_count: int | None,
    ) -> int:
        try:
            with Image.open(
                BytesIO(content)
            ) as source:
                source.load()

                image = ImageOps.exif_transpose(
                    source
                ).convert(
                    "RGB"
                )

                has_exif = bool(
                    source.getexif()
                )

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
        ) as exc:
            raise SanitizedDocumentVerificationError(
                "Sanitized image cannot be decoded."
            ) from exc

        if has_exif:
            raise SanitizedDocumentVerificationError(
                "Sanitized image still contains EXIF metadata."
            )

        self._verify_page_count(
            actual=1,
            expected=expected_page_count,
        )

        for region in regions:
            if region.page_number != 1:
                raise SanitizedDocumentVerificationError(
                    "Image verification region must reference page 1."
                )

            box = self._image_box(
                image=image,
                bbox=region.bbox,
            )

            crop = image.crop(
                box
            )

            if (
                self._image_dark_ratio(
                    crop
                )
                < self._minimum_dark_ratio
            ):
                raise SanitizedDocumentVerificationError(
                    "An approved image redaction region "
                    "is not visually obscured."
                )

        return 1

    @staticmethod
    def _verify_page_count(
        *,
        actual: int,
        expected: int | None,
    ) -> None:
        if (
            expected is not None
            and actual != expected
        ):
            raise SanitizedDocumentVerificationError(
                "Sanitized document page count "
                "does not match the source document."
            )

    @staticmethod
    def _pdf_rectangle(
        *,
        page: pymupdf.Page,
        bbox: NormalizedBoundingBox,
    ) -> pymupdf.Rect:
        # Stored region coordinates refer to the displayed page.
        # get_textbox() expects unrotated page coordinates.
        displayed_rectangle = pymupdf.Rect(
            page.rect.x0 + bbox.x0 * page.rect.width,
            page.rect.y0 + bbox.y0 * page.rect.height,
            page.rect.x0 + bbox.x1 * page.rect.width,
            page.rect.y0 + bbox.y1 * page.rect.height,
        )
        rectangle = pymupdf.Rect(displayed_rectangle * page.derotation_matrix)

        if (
            rectangle.width <= 0
            or rectangle.height <= 0
        ):
            raise SanitizedDocumentVerificationError(
                "Verification region has invalid PDF geometry."
            )

        return rectangle

    @staticmethod
    def _image_box(
        *,
        image: Image.Image,
        bbox: NormalizedBoundingBox,
    ) -> tuple[
        int,
        int,
        int,
        int,
    ]:
        left = max(
            0,
            floor(
                bbox.x0
                * image.width
            ),
        )

        top = max(
            0,
            floor(
                bbox.y0
                * image.height
            ),
        )

        right = min(
            image.width,
            ceil(
                bbox.x1
                * image.width
            ),
        )

        bottom = min(
            image.height,
            ceil(
                bbox.y1
                * image.height
            ),
        )

        if (
            right <= left
            or bottom <= top
        ):
            raise SanitizedDocumentVerificationError(
                "Verification region has invalid image geometry."
            )

        return (
            left,
            top,
            right,
            bottom,
        )

    def _pixmap_dark_ratio(
        self,
        pixmap: pymupdf.Pixmap,
    ) -> float:
        channels = pixmap.n

        if channels < 3:
            raise SanitizedDocumentVerificationError(
                "PDF verification render has an unsupported pixel format."
            )

        samples = pixmap.samples
        pixel_count = (
            pixmap.width
            * pixmap.height
        )

        if pixel_count <= 0:
            raise SanitizedDocumentVerificationError(
                "PDF verification render is empty."
            )

        dark_pixels = 0

        for offset in range(
            0,
            len(samples),
            channels,
        ):
            red = samples[
                offset
            ]
            green = samples[
                offset + 1
            ]
            blue = samples[
                offset + 2
            ]

            if (
                red
                <= self._dark_channel_threshold
                and green
                <= self._dark_channel_threshold
                and blue
                <= self._dark_channel_threshold
            ):
                dark_pixels += 1

        return (
            float(dark_pixels)
            / float(pixel_count)
        )

    def _image_dark_ratio(
        self,
        image: Image.Image,
    ) -> float:
        rgb_image = image.convert(
            "RGB"
        )

        samples = rgb_image.tobytes()

        if not samples:
            raise SanitizedDocumentVerificationError(
                "Image verification crop is empty."
            )

        pixel_count = (
            len(samples)
            // 3
        )

        if pixel_count <= 0:
            raise SanitizedDocumentVerificationError(
                "Image verification crop is empty."
            )

        dark_pixels = 0

        for offset in range(
            0,
            len(samples),
            3,
        ):
            red = samples[offset]
            green = samples[offset + 1]
            blue = samples[offset + 2]

            if (
                red
                <= self._dark_channel_threshold
                and green
                <= self._dark_channel_threshold
                and blue
                <= self._dark_channel_threshold
            ):
                dark_pixels += 1

        return (
            float(dark_pixels)
            / float(pixel_count)
        )
