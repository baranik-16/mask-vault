"""Coordinate-aware local entity detection and protected persistence."""

from __future__ import annotations

import asyncio
import json
from hashlib import sha256
from logging import getLogger
from time import perf_counter
from uuid import UUID, uuid4

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.exceptions import AppError, ResourceNotFoundError
from mask_vault.models.artifact import ArtifactKind, DocumentArtifact
from mask_vault.models.base import utc_now
from mask_vault.models.detection import DetectedEntity, EntityDetectionRun
from mask_vault.models.job import ProcessingJob
from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractionManifest,
)
from mask_vault.modules.document_intelligence.pii.contextual_address import (
    ContextualAddressDetector,
)
from mask_vault.modules.document_intelligence.pii.contextual_ner import (
    ContextualNerDetector,
)
from mask_vault.modules.document_intelligence.pii.merge import (
    merge_detection_candidates,
)
from mask_vault.modules.document_intelligence.pii.presidio_detector import (
    PresidioStructuredDetector,
)
from mask_vault.modules.document_intelligence.pii.structured import (
    StructuredPatternDetector,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import DetectionManifest
from mask_vault.modules.ingestion.storage import DocumentStorage
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    ProcessingJobStatus,
    ProcessingStage,
)

logger = getLogger(__name__)

_DETECTOR_VERSION = "local-entity-detection-v2"


class StructuredPiiDetectionService:
    """Run local entity detectors without storing plaintext PII in PostgreSQL."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        storage: DocumentStorage,
        pattern_detector: StructuredPatternDetector,
        presidio_detector: PresidioStructuredDetector | None,
        presidio_enabled: bool,
        contextual_ner_detector: ContextualNerDetector | None = None,
        contextual_ner_enabled: bool = False,
        contextual_address_detector: ContextualAddressDetector | None = None,
        contextual_address_enabled: bool = False,
    ) -> None:
        self._session = session
        self._storage = storage
        self._pattern_detector = pattern_detector
        self._presidio_detector = presidio_detector
        self._presidio_enabled = presidio_enabled
        self._contextual_ner_detector = contextual_ner_detector
        self._contextual_ner_enabled = contextual_ner_enabled
        self._contextual_address_detector = contextual_address_detector
        self._contextual_address_enabled = contextual_address_enabled

    async def process_job(self, job_id: UUID) -> EntityDetectionRun:
        """Run enabled local detectors over the protected extraction manifest."""

        started = perf_counter()

        job = await self._load_job(job_id)
        document = job.document

        if document.deleted_at is not None:
            raise AppError(
                code="document_unavailable",
                message="The document is no longer available for processing.",
                status_code=409,
            )

        job.status = ProcessingJobStatus.RUNNING
        job.stage = ProcessingStage.DETECTION
        job.progress_percent = 55
        await self._session.commit()

        if self._presidio_enabled and self._presidio_detector is None:
            await self._mark_failed(
                job_id,
                "pii_runtime_unavailable",
            )
            raise AppError(
                code="pii_runtime_unavailable",
                message=(
                    "Local PII detection runtime is required. "
                    "Run scripts/install-pii.ps1 from the project root."
                ),
                status_code=503,
            )

        if self._contextual_ner_enabled and self._contextual_ner_detector is None:
            await self._mark_failed(
                job_id,
                "contextual_ner_runtime_unavailable",
            )
            raise AppError(
                code="contextual_ner_runtime_unavailable",
                message=(
                    "Local contextual NER is enabled but its runtime could not be initialized."
                ),
                status_code=503,
            )

        if self._contextual_address_enabled and self._contextual_address_detector is None:
            await self._mark_failed(
                job_id,
                "contextual_address_runtime_unavailable",
            )
            raise AppError(
                code="contextual_address_runtime_unavailable",
                message=("Local contextual address detection is enabled but unavailable."),
                status_code=503,
            )

        manifest_artifact = await self._load_manifest_artifact(document.id)

        manifest = ExtractionManifest.model_validate_json(
            await self._storage.read(manifest_artifact.storage_key)
        )

        protected_storage_key: str | None = None

        try:
            candidates = []

            for page in manifest.pages:
                index = PageTextIndex.from_page(page)

                candidates.extend(self._pattern_detector.detect(index))

                if self._presidio_enabled and self._presidio_detector is not None:
                    candidates.extend(
                        await asyncio.to_thread(
                            self._presidio_detector.detect,
                            index,
                        )
                    )

                if self._contextual_ner_enabled and self._contextual_ner_detector is not None:
                    candidates.extend(
                        await asyncio.to_thread(
                            self._contextual_ner_detector.detect,
                            index,
                        )
                    )

                if (
                    self._contextual_address_enabled
                    and self._contextual_address_detector is not None
                ):
                    candidates.extend(self._contextual_address_detector.detect(index))

            entities = merge_detection_candidates(candidates)

            completed_at = utc_now()
            run_id = uuid4()

            protected_manifest = DetectionManifest(
                document_id=document.id,
                run_id=run_id,
                entities=entities,
            )

            protected_bytes = json.dumps(
                protected_manifest.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")

            protected_storage_key = await self._storage.put(protected_bytes)

            run = EntityDetectionRun(
                id=run_id,
                document_id=document.id,
                schema_version=protected_manifest.schema_version,
                detector_version=_DETECTOR_VERSION,
                entity_count=len(entities),
                processing_duration_ms=max(
                    0,
                    round((perf_counter() - started) * 1000),
                ),
                completed_at=completed_at,
            )

            self._session.add(run)

            self._session.add(
                DocumentArtifact(
                    document_id=document.id,
                    kind=ArtifactKind.DETECTION_MANIFEST,
                    storage_key=protected_storage_key,
                    media_type="application/json",
                    byte_size=len(protected_bytes),
                    sha256_hex=sha256(protected_bytes).hexdigest(),
                    page_number=None,
                )
            )

            for entity in entities:
                self._session.add(
                    DetectedEntity(
                        run_id=run.id,
                        page_number=entity.page_number,
                        entity_type=entity.entity_type.value,
                        confidence=entity.confidence,
                        bbox_x0=entity.bbox.x0,
                        bbox_y0=entity.bbox.y0,
                        bbox_x1=entity.bbox.x1,
                        bbox_y1=entity.bbox.y1,
                        detector_sources=[source.value for source in entity.sources],
                    )
                )

            job.status = ProcessingJobStatus.QUEUED
            job.stage = ProcessingStage.DETECTION
            job.progress_percent = 65
            job.failure_code = None

            await self._session.commit()

            await self._session.refresh(
                run,
                attribute_names=["entities"],
            )

            logger.info(
                "local_entity_detection_completed",
                extra={
                    "document_id": str(document.id),
                    "job_id": str(job.id),
                    "entity_count": len(entities),
                    "detector_version": _DETECTOR_VERSION,
                    "presidio_enabled": (self._presidio_enabled),
                    "contextual_ner_enabled": (self._contextual_ner_enabled),
                    "contextual_address_enabled": (self._contextual_address_enabled),
                },
            )

            return run

        except Exception as exc:
            await self._session.rollback()

            if protected_storage_key is not None:
                try:
                    await self._storage.delete(protected_storage_key)
                except Exception:
                    logger.warning(
                        "detection_manifest_cleanup_failed",
                        extra={
                            "job_id": str(job_id),
                        },
                    )

            failure_code = exc.code if isinstance(exc, AppError) else "pii_detection_failed"

            await self._mark_failed(
                job_id,
                failure_code,
            )

            if isinstance(exc, AppError):
                raise

            raise AppError(
                code="pii_detection_failed",
                message=("The document could not complete local entity detection."),
                status_code=500,
            ) from exc

    async def get_latest_run(
        self,
        document_id: UUID,
    ) -> EntityDetectionRun:
        """Return the latest safe entity-detection result."""

        result = await self._session.execute(
            select(EntityDetectionRun)
            .where(EntityDetectionRun.document_id == document_id)
            .order_by(desc(EntityDetectionRun.completed_at))
            .limit(1)
        )

        run = result.scalar_one_or_none()

        if run is None:
            raise ResourceNotFoundError("entity_detection_run")

        await self._session.refresh(
            run,
            attribute_names=["entities"],
        )

        return run

    async def _load_job(
        self,
        job_id: UUID,
    ) -> ProcessingJob:
        result = await self._session.execute(
            select(ProcessingJob).where(ProcessingJob.id == job_id)
        )

        job = result.scalar_one_or_none()

        if job is None:
            raise ResourceNotFoundError("processing_job")

        await self._session.refresh(
            job,
            attribute_names=["document"],
        )

        return job

    async def _load_manifest_artifact(
        self,
        document_id: UUID,
    ) -> DocumentArtifact:
        result = await self._session.execute(
            select(DocumentArtifact)
            .where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.kind == ArtifactKind.EXTRACTION_MANIFEST,
            )
            .order_by(desc(DocumentArtifact.created_at))
            .limit(1)
        )

        artifact = result.scalar_one_or_none()

        if artifact is None:
            raise ResourceNotFoundError("extraction_manifest")

        return artifact

    async def _mark_failed(
        self,
        job_id: UUID,
        failure_code: str,
    ) -> None:
        try:
            result = await self._session.execute(
                select(ProcessingJob).where(ProcessingJob.id == job_id)
            )

            job = result.scalar_one_or_none()

            if job is None:
                return

            await self._session.refresh(
                job,
                attribute_names=["document"],
            )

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
                "pii_detection_failure_state_update_failed",
                extra={
                    "job_id": str(job_id),
                },
            )
