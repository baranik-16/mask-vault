
"""Document-ingestion application service."""

from __future__ import annotations

from datetime import timedelta
from logging import getLogger
from uuid import UUID, uuid4

from fastapi import UploadFile
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.config import Settings
from mask_vault.core.exceptions import AppError, ResourceNotFoundError
from mask_vault.models.artifact import DocumentArtifact
from mask_vault.models.base import utc_now
from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob
from mask_vault.models.user import LEGACY_ADMIN_ID
from mask_vault.modules.ingestion.storage import DocumentStorage
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    DocumentType,
    ProcessingJobStatus,
    ProcessingStage,
    SharingPurpose,
)
from mask_vault.modules.ingestion.validator import DocumentUploadValidator

logger = getLogger(__name__)


class DocumentIngestionService:
    """Coordinate validation, encrypted storage, database state, and deletion."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        storage: DocumentStorage,
        validator: DocumentUploadValidator,
        settings: Settings,
    ) -> None:
        self._session = session
        self._storage = storage
        self._validator = validator
        self._settings = settings

    async def ingest(
        self,
        *,
        upload: UploadFile,
        document_type: DocumentType,
        sharing_purpose: SharingPurpose,
        owner_id: UUID = LEGACY_ADMIN_ID,
    ) -> tuple[Document, ProcessingJob]:
        """Validate and encrypt a document, then atomically create its lifecycle records."""

        validated = await self._validator.validate(upload)
        storage_key = await self._storage.put(validated.content)
        now = utc_now()
        document_id = uuid4()
        job_id = uuid4()

        document = Document(
            id=document_id,
            owner_id=owner_id,
            document_type=document_type,
            sharing_purpose=sharing_purpose,
            status=DocumentStatus.QUEUED,
            media_type=validated.media_type,
            file_extension=validated.file_extension,
            byte_size=validated.byte_size,
            page_count=validated.page_count,
            sha256_hex=validated.sha256_hex,
            storage_key=storage_key,
            retention_expires_at=now + timedelta(hours=self._settings.retention_hours),
        )
        job = ProcessingJob(
            id=job_id,
            document_id=document_id,
            status=ProcessingJobStatus.QUEUED,
            stage=ProcessingStage.PREPROCESSING,
            progress_percent=0,
        )

        self._session.add_all([document, job])
        try:
            await self._session.commit()
        except Exception as exc:
            await self._session.rollback()
            await self._storage.delete(storage_key)
            raise AppError(
                code="document_record_failed",
                message="The document could not be registered for processing.",
                status_code=500,
            ) from exc

        logger.info(
            "document_ingested",
            extra={
                "document_id": str(document.id),
                "job_id": str(job.id),
                "media_type": document.media_type,
                "byte_size": document.byte_size,
                "page_count": document.page_count,
            },
        )
        return document, job

    async def get_document(self, document_id: UUID) -> Document:
        """Fetch an active document without exposing its encrypted storage key."""

        result = await self._session.execute(
            select(Document).where(Document.id == document_id, Document.deleted_at.is_(None))
        )
        document = result.scalar_one_or_none()
        if document is None:
            raise ResourceNotFoundError("document")
        return document

    async def get_job(self, job_id: UUID) -> ProcessingJob:
        """Fetch a processing job."""

        result = await self._session.execute(
            select(ProcessingJob).where(ProcessingJob.id == job_id)
        )
        job = result.scalar_one_or_none()
        if job is None:
            raise ResourceNotFoundError("processing_job")
        return job

    async def delete_document(self, document_id: UUID) -> Document:
        """Delete encrypted bytes now and retain only minimal lifecycle metadata."""

        result = await self._session.execute(select(Document).where(Document.id == document_id))
        document = result.scalar_one_or_none()
        if document is None:
            raise ResourceNotFoundError("document")

        if document.deleted_at is not None:
            return document

        if document.storage_key is not None:
            await self._storage.delete(document.storage_key)

        artifact_result = await self._session.execute(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        for artifact in artifact_result.scalars().all():
            await self._storage.delete(artifact.storage_key)
        await self._session.execute(
            delete(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )

        now = utc_now()
        document.storage_key = None
        document.status = DocumentStatus.DELETED
        document.deleted_at = now

        await self._session.execute(
            update(ProcessingJob)
            .where(
                ProcessingJob.document_id == document_id,
                ProcessingJob.status.in_([ProcessingJobStatus.QUEUED, ProcessingJobStatus.RUNNING]),
            )
            .values(
                status=ProcessingJobStatus.CANCELLED,
                completed_at=now,
                failure_code="document_deleted",
            )
        )
        await self._session.commit()

        logger.info("document_deleted", extra={"document_id": str(document.id)})
        return document
