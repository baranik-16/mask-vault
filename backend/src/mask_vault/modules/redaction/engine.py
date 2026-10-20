"""Irreversible PDF and image redaction engine."""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from math import ceil, floor

import pymupdf
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.redaction.types import (
    RedactionRegion,
    SanitizedDocument,
)


class PermanentRedactionError(RuntimeError):
    """Raised when permanent sanitization cannot be completed."""


class PermanentRedactionEngine:
    """Permanently remove approved regions from PDF or image documents."""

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
        padding_ratio: float = 0.002,
    ) -> None:
        if not 0.0 <= padding_ratio <= 0.05:
            raise ValueError(
                "padding_ratio must be between 0.0 and 0.05"
            )

        self._padding_ratio = padding_ratio

    def redact(
        self,
        *,
        content: bytes,
        media_type: str,
        regions: Sequence[RedactionRegion],
    ) -> SanitizedDocument:
        """Return rewritten bytes with every approved region removed."""

        if not content:
            raise PermanentRedactionError(
                "Source document content is empty."
            )

        normalized_media_type = media_type.lower().strip()

        if normalized_media_type == self._PDF_MEDIA_TYPE:
            return self._redact_pdf(
                content=content,
                regions=regions,
            )

        if normalized_media_type in self._IMAGE_MEDIA_TYPES:
            return self._redact_image(
                content=content,
                media_type=normalized_media_type,
                regions=regions,
            )

        raise PermanentRedactionError(
            "Permanent redaction is unsupported for this media type."
        )

    def _redact_pdf(
        self,
        *,
        content: bytes,
        regions: Sequence[RedactionRegion],
    ) -> SanitizedDocument:
        try:
            document = pymupdf.open(
                stream=content,
                filetype="pdf",
            )
        except (RuntimeError, ValueError) as exc:
            raise PermanentRedactionError(
                "The source PDF could not be opened."
            ) from exc

        try:
            regions_by_page: dict[int, list[RedactionRegion]] = {}

            for region in regions:
                if region.page_number > document.page_count:
                    raise PermanentRedactionError(
                        "A redaction region references an unavailable page."
                    )

                regions_by_page.setdefault(
                    region.page_number,
                    [],
                ).append(region)

            for page_number, page_regions in regions_by_page.items():
                page = document.load_page(page_number - 1)

                for region in page_regions:
                    rectangle = self._pdf_rectangle(
                        page=page,
                        bbox=region.bbox,
                    )

                    page.add_redact_annot(
                        rectangle,
                        fill=(0.0, 0.0, 0.0),
                    )

                # PyMuPDF redaction physically removes overlapping
                # PDF content; this is not a cosmetic overlay.
                page.apply_redactions()

            output = document.tobytes(
                garbage=4,
                clean=True,
                deflate=True,
            )

        except PermanentRedactionError:
            raise
        except (RuntimeError, ValueError) as exc:
            raise PermanentRedactionError(
                "The PDF could not be permanently redacted."
            ) from exc
        finally:
            document.close()

        return SanitizedDocument(
            content=output,
            media_type=self._PDF_MEDIA_TYPE,
            redaction_count=len(regions),
        )

    def _redact_image(
        self,
        *,
        content: bytes,
        media_type: str,
        regions: Sequence[RedactionRegion],
    ) -> SanitizedDocument:
        try:
            source = Image.open(BytesIO(content))
            source.load()

            # Respect camera orientation before applying the normalized
            # coordinates, then emit new pixels without source metadata.
            image = ImageOps.exif_transpose(source).convert("RGB")
            source.close()

        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise PermanentRedactionError(
                "The source image could not be opened."
            ) from exc

        for region in regions:
            if region.page_number != 1:
                image.close()

                raise PermanentRedactionError(
                    "Image redaction regions must reference page 1."
                )

        draw = ImageDraw.Draw(image)

        for region in regions:
            left, top, right, bottom = self._image_rectangle(
                width=image.width,
                height=image.height,
                bbox=region.bbox,
            )

            draw.rectangle(
                (left, top, right, bottom),
                fill=(0, 0, 0),
            )

        output = BytesIO()

        try:
            if media_type == "image/png":
                image.save(
                    output,
                    format="PNG",
                    optimize=True,
                )
                output_media_type = "image/png"
            else:
                image.save(
                    output,
                    format="JPEG",
                    quality=95,
                    optimize=True,
                )
                output_media_type = "image/jpeg"

            sanitized_bytes = output.getvalue()
        except OSError as exc:
            raise PermanentRedactionError(
                "The sanitized image could not be encoded."
            ) from exc
        finally:
            image.close()
            output.close()

        return SanitizedDocument(
            content=sanitized_bytes,
            media_type=output_media_type,
            redaction_count=len(regions),
        )

    def _pdf_rectangle(
        self,
        *,
        page: pymupdf.Page,
        bbox: NormalizedBoundingBox,
    ) -> pymupdf.Rect:
        x0, y0, x1, y1 = self._expanded_box(bbox)

        # Detection coordinates follow the displayed (rotated) page.
        # PyMuPDF redaction annotations require unrotated page space.
        displayed_rectangle = pymupdf.Rect(
            page.rect.x0 + (x0 * page.rect.width),
            page.rect.y0 + (y0 * page.rect.height),
            page.rect.x0 + (x1 * page.rect.width),
            page.rect.y0 + (y1 * page.rect.height),
        )
        rectangle = pymupdf.Rect(displayed_rectangle * page.derotation_matrix)

        if rectangle.is_empty or rectangle.is_infinite:
            raise PermanentRedactionError(
                "A redaction region produced an invalid PDF rectangle."
            )

        return rectangle

    def _image_rectangle(
        self,
        *,
        width: int,
        height: int,
        bbox: NormalizedBoundingBox,
    ) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = self._expanded_box(bbox)

        left = max(
            0,
            min(width - 1, floor(x0 * width)),
        )
        top = max(
            0,
            min(height - 1, floor(y0 * height)),
        )
        right = max(
            left,
            min(width - 1, ceil(x1 * width) - 1),
        )
        bottom = max(
            top,
            min(height - 1, ceil(y1 * height) - 1),
        )

        return left, top, right, bottom

    def _expanded_box(
        self,
        bbox: NormalizedBoundingBox,
    ) -> tuple[float, float, float, float]:
        return (
            max(0.0, bbox.x0 - self._padding_ratio),
            max(0.0, bbox.y0 - self._padding_ratio),
            min(1.0, bbox.x1 + self._padding_ratio),
            min(1.0, bbox.y1 + self._padding_ratio),
        )
