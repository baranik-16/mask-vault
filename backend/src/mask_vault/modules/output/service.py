"""Controlled access to independently verified sanitized documents."""

from __future__ import annotations

from hashlib import sha256
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.exceptions import (
    AppError,
    ResourceNotFoundError,
)
from mask_vault.models.artifact import (
    ArtifactKind,
    DocumentArtifact,
)
from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob
from mask_vault.modules.ingestion.storage import DocumentStorage
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    ProcessingJobStatus,
    ProcessingStage,
)
from mask_vault.modules.output.types import SanitizedOutput

_MEDIA_EXTENSIONS = {
    "application/pdf": ".pdf",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
}


class SanitizedOutputService:
    """Release only independently verified sanitized artifacts."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        storage: DocumentStorage,
    ) -> None:
        self._session = session
        self._storage = storage

    async def load(
        self,
        document_id: UUID,
    ) -> SanitizedOutput:
        """Return verified sanitized bytes, never original upload bytes."""

        document = await self._session.get(
            Document,
            document_id,
        )

        if document is None:
            raise ResourceNotFoundError(
                "document"
            )

        if (
            document.deleted_at is not None
            or document.status
            == DocumentStatus.DELETED
        ):
            raise AppError(
                code="document_unavailable",
                message=(
                    "The document is no longer available."
                ),
                status_code=404,
            )

        if (
            document.status
            != DocumentStatus.COMPLETED
        ):
            raise AppError(
                code="sanitized_output_not_ready",
                message=(
                    "Sanitized output is available only "
                    "after successful verification."
                ),
                status_code=409,
            )

        job = await self._load_latest_job(
            document.id
        )

        if (
            job is None
            or job.status
            != ProcessingJobStatus.COMPLETED
            or job.stage
            != ProcessingStage.COMPLETE
        ):
            raise AppError(
                code="sanitized_output_not_ready",
                message=(
                    "Sanitized output has not completed "
                    "independent verification."
                ),
                status_code=409,
            )

        artifact = await self._load_sanitized_artifact(
            document.id
        )

        if artifact is None:
            raise AppError(
                code="sanitized_document_missing",
                message=(
                    "Verified sanitized output is unavailable."
                ),
                status_code=409,
            )

        media_type = (
            artifact.media_type
            .strip()
            .lower()
        )

        extension = _MEDIA_EXTENSIONS.get(
            media_type
        )

        if extension is None:
            raise AppError(
                code="sanitized_output_invalid",
                message=(
                    "The sanitized output has an unsupported "
                    "media type."
                ),
                status_code=409,
            )

        if (
            media_type
            != document.media_type.strip().lower()
        ):
            raise AppError(
                code="sanitized_output_integrity_failed",
                message=(
                    "Sanitized output metadata does not match "
                    "the verified document."
                ),
                status_code=409,
            )

        content = await self._storage.read(
            artifact.storage_key
        )

        digest = sha256(
            content
        ).hexdigest()

        if (
            len(content)
            != artifact.byte_size
            or digest
            != artifact.sha256_hex
        ):
            raise AppError(
                code="sanitized_output_integrity_failed",
                message=(
                    "Sanitized output failed its integrity check."
                ),
                status_code=409,
            )

        return SanitizedOutput(
            content=content,
            media_type=media_type,
            filename=(
                "mask-vault-sanitized-"
                f"{document.id}"
                f"{extension}"
            ),
            sha256_hex=digest,
        )

    async def _load_latest_job(
        self,
        document_id: UUID,
    ) -> ProcessingJob | None:
        result = await self._session.execute(
            select(
                ProcessingJob
            )
            .where(
                ProcessingJob.document_id
                == document_id
            )
            .order_by(
                ProcessingJob.created_at.desc()
            )
            .limit(1)
        )

        return result.scalar_one_or_none()

    async def _load_sanitized_artifact(
        self,
        document_id: UUID,
    ) -> DocumentArtifact | None:
        result = await self._session.execute(
            select(
                DocumentArtifact
            )
            .where(
                DocumentArtifact.document_id
                == document_id,
                DocumentArtifact.kind
                == ArtifactKind.SANITIZED_DOCUMENT,
            )
            .order_by(
                DocumentArtifact.created_at.desc()
            )
            .limit(1)
        )

        return result.scalar_one_or_none()
