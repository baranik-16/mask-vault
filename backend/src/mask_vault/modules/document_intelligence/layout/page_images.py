"""Local page-image loading for layout-aware document analysis."""

from __future__ import annotations

from io import BytesIO
from uuid import UUID

import pymupdf
from PIL import Image
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.exceptions import AppError
from mask_vault.models.artifact import (
    ArtifactKind,
    DocumentArtifact,
)
from mask_vault.models.document import Document
from mask_vault.modules.ingestion.storage import (
    DocumentStorage,
)


class DocumentPageImageProvider:
    """Provide local RGB page images without persisting extra plaintext."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        storage: DocumentStorage,
        render_dpi: int,
    ) -> None:
        if render_dpi <= 0:
            raise ValueError("render_dpi must be greater than zero.")

        self._session = session
        self._storage = storage
        self._render_dpi = render_dpi

    async def load_pages(
        self,
        *,
        document: Document,
        page_numbers: set[int],
    ) -> dict[int, Image.Image]:
        """Load existing protected renders and render missing PDF pages."""

        if not page_numbers:
            return {}

        if any(page_number < 1 for page_number in page_numbers):
            raise ValueError("Page numbers must be one-based.")

        images = await self._load_existing_renders(
            document_id=document.id,
            page_numbers=page_numbers,
        )

        missing_pages = page_numbers - set(images)

        if not missing_pages:
            return images

        if document.media_type != "application/pdf":
            self.close_pages(images)

            raise AppError(
                code="layout_page_render_unavailable",
                message=("A normalized page render is required for local layout analysis."),
                status_code=503,
            )

        if document.storage_key is None:
            self.close_pages(images)

            raise AppError(
                code="document_unavailable",
                message=("The document source is no longer available for processing."),
                status_code=409,
            )

        source = await self._storage.read(document.storage_key)

        try:
            rendered = _render_pdf_pages(
                source=source,
                page_numbers=missing_pages,
                dpi=self._render_dpi,
            )

        except Exception:
            self.close_pages(images)
            raise

        images.update(rendered)

        return images

    async def _load_existing_renders(
        self,
        *,
        document_id: UUID,
        page_numbers: set[int],
    ) -> dict[int, Image.Image]:
        result = await self._session.execute(
            select(DocumentArtifact)
            .where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.kind == ArtifactKind.PAGE_RENDER,
                DocumentArtifact.page_number.in_(page_numbers),
            )
            .order_by(desc(DocumentArtifact.created_at))
        )

        artifacts = result.scalars().all()

        images: dict[
            int,
            Image.Image,
        ] = {}

        for artifact in artifacts:
            page_number = artifact.page_number

            if page_number is None or page_number in images:
                continue

            content = await self._storage.read(artifact.storage_key)

            images[page_number] = _decode_image(content)

        return images

    @staticmethod
    def close_pages(
        images: dict[
            int,
            Image.Image,
        ],
    ) -> None:
        """Close all in-memory page images."""

        for image in images.values():
            image.close()


def _decode_image(
    content: bytes,
) -> Image.Image:
    with Image.open(BytesIO(content)) as image:
        return image.convert("RGB").copy()


def _render_pdf_pages(
    *,
    source: bytes,
    page_numbers: set[int],
    dpi: int,
) -> dict[int, Image.Image]:
    """Render selected PDF pages in memory."""

    document = pymupdf.open(
        stream=source,
        filetype="pdf",
    )

    rendered: dict[
        int,
        Image.Image,
    ] = {}

    try:
        for page_number in sorted(page_numbers):
            if page_number < 1 or page_number > document.page_count:
                raise ValueError("Requested page number is outside the PDF page range.")

            page = document.load_page(page_number - 1)

            pixmap = page.get_pixmap(
                dpi=dpi,
                alpha=False,
            )

            rendered[page_number] = _decode_image(pixmap.tobytes("png"))

    except Exception:
        for image in rendered.values():
            image.close()

        raise

    finally:
        document.close()

    return rendered
