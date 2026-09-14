"""OCR enrichment of protected extraction manifests."""

from __future__ import annotations

import asyncio
import json
from hashlib import sha256
from logging import getLogger
from statistics import fmean
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.exceptions import AppError, ResourceNotFoundError
from mask_vault.models.artifact import ArtifactKind, DocumentArtifact
from mask_vault.models.base import utc_now
from mask_vault.models.job import ProcessingJob
from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractionManifest,
    PageContentKind,
    TextSource,
)
from mask_vault.modules.document_intelligence.ocr.engine import OcrEngine
from mask_vault.modules.document_intelligence.ocr.merge import merge_text_spans
from mask_vault.modules.ingestion.storage import DocumentStorage
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    ProcessingJobStatus,
    ProcessingStage,
)

logger = getLogger(__name__)


class OcrEnrichmentService:
    """Enrich raster-backed pages and persist a unified encrypted manifest."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        storage: DocumentStorage,
        engine: OcrEngine | None,
        enabled: bool = True,
    ) -> None:
        self._session = session
        self._storage = storage
        self._engine = engine
        self._enabled = enabled

    async def process_job(self, job_id: UUID) -> ExtractionManifest:
        """Run OCR only where raster extraction is required."""

        job = await self._load_job(job_id)
        document = job.document

        if document.deleted_at is not None:
            raise AppError(
                code="document_unavailable",
                message="The document is no longer available for processing.",
                status_code=409,
            )

        manifest_artifact = await self._load_manifest_artifact(document.id)
        manifest = ExtractionManifest.model_validate_json(
            await self._storage.read(manifest_artifact.storage_key)
        )
        render_artifacts = await self._load_page_renders(document.id)

        job.status = ProcessingJobStatus.RUNNING
        job.stage = ProcessingStage.OCR
        job.progress_percent = 40
        await self._session.commit()

        if not render_artifacts:
            job.status = ProcessingJobStatus.QUEUED
            job.stage = ProcessingStage.DETECTION
            job.progress_percent = 50
            await self._session.commit()
            return manifest

        if not self._enabled:
            await self._mark_failed(job_id, "ocr_disabled")
            raise AppError(
                code="ocr_disabled",
                message="Local OCR is disabled for this Mask-Vault environment.",
                status_code=503,
            )

        if self._engine is None:
            await self._mark_failed(job_id, "ocr_runtime_unavailable")
            raise AppError(
                code="ocr_runtime_unavailable",
                message=(
                    "Local OCR runtime is required for this document. "
                    "Run scripts/install-ocr.ps1 from the project root."
                ),
                status_code=503,
            )

        new_storage_key: str | None = None
        old_storage_key = manifest_artifact.storage_key

        try:
            render_by_page = {
                artifact.page_number: artifact
                for artifact in render_artifacts
                if artifact.page_number is not None
            }

            ocr_confidences: list[float] = []
            ocr_span_count = 0
            for page in manifest.pages:
                artifact = render_by_page.get(page.page_number)
                if artifact is None:
                    continue

                image_bytes = await self._storage.read(artifact.storage_key)
                ocr_spans = await asyncio.to_thread(self._engine.recognize, image_bytes)
                ocr_span_count += len(ocr_spans)
                ocr_confidences.extend(span.confidence for span in ocr_spans)

                native_spans = [
                    span for span in page.text_spans if span.source is TextSource.NATIVE_PDF
                ]
                if page.content_kind is PageContentKind.MIXED_CONTENT:
                    page.text_spans = merge_text_spans(native_spans, ocr_spans)
                else:
                    page.text_spans = ocr_spans

            manifest_bytes = json.dumps(
                manifest.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            new_storage_key = await self._storage.put(manifest_bytes)

            manifest_artifact.storage_key = new_storage_key
            manifest_artifact.byte_size = len(manifest_bytes)
            manifest_artifact.sha256_hex = sha256(manifest_bytes).hexdigest()

            job.status = ProcessingJobStatus.QUEUED
            job.stage = ProcessingStage.DETECTION
            job.progress_percent = 50
            job.failure_code = None
            await self._session.commit()

            try:
                await self._storage.delete(old_storage_key)
            except Exception:
                logger.warning(
                    "superseded_manifest_cleanup_failed",
                    extra={"document_id": str(document.id)},
                )

            logger.info(
                "document_ocr_completed",
                extra={
                    "document_id": str(document.id),
                    "job_id": str(job.id),
                    "ocr_page_count": len(render_artifacts),
                    "ocr_span_count": ocr_span_count,
                    "average_ocr_confidence": (
                        round(fmean(ocr_confidences), 4) if ocr_confidences else None
                    ),
                },
            )
            return manifest
        except Exception as exc:
            await self._session.rollback()
            if new_storage_key is not None:
                try:
                    await self._storage.delete(new_storage_key)
                except Exception:
                    logger.warning(
                        "ocr_manifest_cleanup_failed",
                        extra={"job_id": str(job_id)},
                    )
            failure_code = exc.code if isinstance(exc, AppError) else "ocr_failed"
            await self._mark_failed(job_id, failure_code)
            if isinstance(exc, AppError):
                raise
            raise AppError(
                code="ocr_failed",
                message="The document could not be read by the local OCR pipeline.",
                status_code=500,
            ) from exc

    async def _load_job(self, job_id: UUID) -> ProcessingJob:
        result = await self._session.execute(
            select(ProcessingJob).where(ProcessingJob.id == job_id)
        )
        job = result.scalar_one_or_none()
        if job is None:
            raise ResourceNotFoundError("processing_job")
        await self._session.refresh(job, attribute_names=["document"])
        return job

    async def _load_manifest_artifact(self, document_id: UUID) -> DocumentArtifact:
        result = await self._session.execute(
            select(DocumentArtifact).where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.kind == ArtifactKind.EXTRACTION_MANIFEST,
            )
        )
        artifact = result.scalar_one_or_none()
        if artifact is None:
            raise ResourceNotFoundError("extraction_manifest")
        return artifact

    async def _load_page_renders(self, document_id: UUID) -> list[DocumentArtifact]:
        result = await self._session.execute(
            select(DocumentArtifact)
            .where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.kind == ArtifactKind.PAGE_RENDER,
            )
            .order_by(DocumentArtifact.page_number)
        )
        return list(result.scalars().all())

    async def _mark_failed(self, job_id: UUID, failure_code: str) -> None:
        try:
            result = await self._session.execute(
                select(ProcessingJob).where(ProcessingJob.id == job_id)
            )
            job = result.scalar_one_or_none()
            if job is None:
                return
            await self._session.refresh(job, attribute_names=["document"])
            if job.document.deleted_at is not None:
                job.status = ProcessingJobStatus.CANCELLED
                job.failure_code = "document_deleted"
            else:
                job.status = ProcessingJobStatus.FAILED
                job.failure_code = failure_code
                job.document.status = DocumentStatus.FAILED
            job.completed_at = utc_now()
            await self._session.commit()
        except Exception:
            await self._session.rollback()
            logger.exception(
                "ocr_failure_state_update_failed",
                extra={"job_id": str(job_id)},
            )
