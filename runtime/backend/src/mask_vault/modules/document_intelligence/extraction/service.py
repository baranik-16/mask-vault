"""Coordinate-aware document preprocessing application service."""

from __future__ import annotations

import json
from hashlib import sha256
from logging import getLogger
from time import perf_counter
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.exceptions import AppError, ResourceNotFoundError
from mask_vault.models.analysis import DocumentAnalysis
from mask_vault.models.artifact import ArtifactKind, DocumentArtifact
from mask_vault.models.base import utc_now
from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob
from mask_vault.modules.document_intelligence.extraction.image_processor import ImagePageNormalizer
from mask_vault.modules.document_intelligence.extraction.pdf_extractor import PdfCoordinateExtractor
from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractionManifest,
    PageContentKind,
    PageExtraction,
)
from mask_vault.modules.ingestion.storage import DocumentStorage
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    ProcessingJobStatus,
    ProcessingStage,
)

logger = getLogger(__name__)


class DocumentPreprocessingService:
    """Decrypt, inspect, normalize, and persist protected extraction artifacts."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        storage: DocumentStorage,
        pdf_extractor: PdfCoordinateExtractor,
        image_normalizer: ImagePageNormalizer,
    ) -> None:
        self._session = session
        self._storage = storage
        self._pdf_extractor = pdf_extractor
        self._image_normalizer = image_normalizer

    async def process_job(self, job_id: UUID) -> DocumentAnalysis:
        """Run preprocessing once and advance the job to the detection boundary."""

        job = await self._load_job(job_id)
        document = job.document
        if document.deleted_at is not None or document.storage_key is None:
            raise AppError(
                code="document_unavailable",
                message="The document is no longer available for processing.",
                status_code=409,
            )

        existing = await self._load_analysis(document.id)
        if existing is not None:
            return existing

        started = perf_counter()
        job.status = ProcessingJobStatus.RUNNING
        job.stage = ProcessingStage.PREPROCESSING
        job.progress_percent = 10
        job.started_at = job.started_at or utc_now()
        document.status = DocumentStatus.PROCESSING
        await self._session.commit()

        created_storage_keys: list[str] = []
        try:
            source = await self._storage.read(document.storage_key)
            pages, renders = self._extract_source(document=document, source=source)

            job.stage = ProcessingStage.EXTRACTION
            job.progress_percent = 20
            await self._session.commit()

            artifacts: list[DocumentArtifact] = []
            for page_number, render_bytes in renders:
                storage_key = await self._storage.put(render_bytes)
                created_storage_keys.append(storage_key)
                artifacts.append(
                    DocumentArtifact(
                        id=uuid4(),
                        document_id=document.id,
                        kind=ArtifactKind.PAGE_RENDER,
                        storage_key=storage_key,
                        media_type="image/png",
                        byte_size=len(render_bytes),
                        sha256_hex=sha256(render_bytes).hexdigest(),
                        page_number=page_number,
                    )
                )

            manifest = ExtractionManifest(
                document_id=document.id,
                media_type=document.media_type,
                pages=pages,
            )
            manifest_bytes = json.dumps(
                manifest.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            manifest_storage_key = await self._storage.put(manifest_bytes)
            created_storage_keys.append(manifest_storage_key)
            artifacts.append(
                DocumentArtifact(
                    id=uuid4(),
                    document_id=document.id,
                    kind=ArtifactKind.EXTRACTION_MANIFEST,
                    storage_key=manifest_storage_key,
                    media_type="application/vnd.mask-vault.extraction+json",
                    byte_size=len(manifest_bytes),
                    sha256_hex=sha256(manifest_bytes).hexdigest(),
                    page_number=None,
                )
            )

            elapsed_ms = max(1, round((perf_counter() - started) * 1000))
            analysis = DocumentAnalysis(
                id=uuid4(),
                document_id=document.id,
                schema_version=manifest.schema_version,
                page_count=len(pages),
                native_text_pages=sum(
                    page.content_kind is PageContentKind.NATIVE_TEXT for page in pages
                ),
                image_only_pages=sum(
                    page.content_kind is PageContentKind.IMAGE_ONLY for page in pages
                ),
                mixed_content_pages=sum(
                    page.content_kind is PageContentKind.MIXED_CONTENT for page in pages
                ),
                extracted_word_count=sum(len(page.text_spans) for page in pages),
                rendered_page_count=len(renders),
                processing_duration_ms=elapsed_ms,
                completed_at=utc_now(),
            )

            self._session.add_all([*artifacts, analysis])
            job.status = ProcessingJobStatus.QUEUED
            job.stage = ProcessingStage.DETECTION
            job.progress_percent = 35
            job.failure_code = None
            await self._session.commit()

            logger.info(
                "document_preprocessing_completed",
                extra={
                    "document_id": str(document.id),
                    "job_id": str(job.id),
                    "page_count": analysis.page_count,
                    "extracted_word_count": analysis.extracted_word_count,
                    "rendered_page_count": analysis.rendered_page_count,
                    "processing_duration_ms": analysis.processing_duration_ms,
                },
            )
            return analysis
        except Exception as exc:
            await self._session.rollback()
            for storage_key in created_storage_keys:
                try:
                    await self._storage.delete(storage_key)
                except Exception:
                    logger.warning(
                        "processing_artifact_cleanup_failed",
                        extra={"job_id": str(job_id)},
                    )
            await self._mark_failed(job_id)
            if isinstance(exc, AppError):
                raise
            raise AppError(
                code="preprocessing_failed",
                message="The document could not be prepared for analysis.",
                status_code=500,
            ) from exc

    async def get_analysis(self, document_id: UUID) -> DocumentAnalysis:
        analysis = await self._load_analysis(document_id)
        if analysis is None:
            raise ResourceNotFoundError("document_analysis")
        return analysis

    async def read_manifest(self, document_id: UUID) -> ExtractionManifest:
        """Load protected text/coordinate data for trusted backend pipeline components."""

        result = await self._session.execute(
            select(DocumentArtifact).where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.kind == ArtifactKind.EXTRACTION_MANIFEST,
            )
        )
        artifact = result.scalar_one_or_none()
        if artifact is None:
            raise ResourceNotFoundError("extraction_manifest")
        payload = await self._storage.read(artifact.storage_key)
        return ExtractionManifest.model_validate_json(payload)

    async def _load_job(self, job_id: UUID) -> ProcessingJob:
        result = await self._session.execute(
            select(ProcessingJob).where(ProcessingJob.id == job_id)
        )
        job = result.scalar_one_or_none()
        if job is None:
            raise ResourceNotFoundError("processing_job")
        await self._session.refresh(job, attribute_names=["document"])
        return job

    async def _load_analysis(self, document_id: UUID) -> DocumentAnalysis | None:
        result = await self._session.execute(
            select(DocumentAnalysis).where(DocumentAnalysis.document_id == document_id)
        )
        return result.scalar_one_or_none()

    def _extract_source(
        self,
        *,
        document: Document,
        source: bytes,
    ) -> tuple[list[PageExtraction], list[tuple[int, bytes]]]:
        if document.media_type == "application/pdf":
            extracted = self._pdf_extractor.extract(source)
            return extracted.pages, [
                (render.page_number, render.content) for render in extracted.rendered_pages
            ]

        normalized = self._image_normalizer.normalize(source)
        page = PageExtraction(
            page_number=1,
            width=float(normalized.width),
            height=float(normalized.height),
            source_coordinate_unit="pixels",
            content_kind=PageContentKind.IMAGE_ONLY,
            image_coverage_ratio=1.0,
            text_spans=[],
            render_required=True,
        )
        return [page], [(1, normalized.content)]

    async def _mark_failed(self, job_id: UUID) -> None:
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
                job.completed_at = utc_now()
                await self._session.commit()
                return
            job.status = ProcessingJobStatus.FAILED
            job.failure_code = "preprocessing_failed"
            job.completed_at = utc_now()
            job.document.status = DocumentStatus.FAILED
            await self._session.commit()
        except Exception:
            await self._session.rollback()
            logger.exception(
                "processing_failure_state_update_failed",
                extra={"job_id": str(job_id)},
            )
