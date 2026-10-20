"""Local visual sensitive-content detection and protected persistence."""

from __future__ import annotations

import json
from hashlib import sha256
from logging import getLogger
from time import perf_counter
from uuid import UUID, uuid4

import cv2
import numpy as np
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.exceptions import AppError, ResourceNotFoundError
from mask_vault.models.artifact import ArtifactKind, DocumentArtifact
from mask_vault.models.base import utc_now
from mask_vault.models.job import ProcessingJob
from mask_vault.models.vision import DetectedVisualRegion, VisualDetectionRun
from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    ExtractionManifest,
)
from mask_vault.modules.document_intelligence.layout.page_images import (
    DocumentPageImageProvider,
)
from mask_vault.modules.document_intelligence.vision.photo_detector import (
    PhotographDetector,
)
from mask_vault.modules.document_intelligence.vision.qr_detector import (
    QrCodeDetector,
)
from mask_vault.modules.document_intelligence.vision.qr_fallback import (
    detect_qr_fallback,
)
from mask_vault.modules.document_intelligence.vision.signature_detector import (
    SignatureDetector,
    exclude_recognized_printed_text,
)
from mask_vault.modules.document_intelligence.vision.types import (
    VisualDetectionCandidate,
    VisualDetectionManifest,
)
from mask_vault.modules.ingestion.storage import DocumentStorage
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    ProcessingJobStatus,
    ProcessingStage,
)

logger = getLogger(__name__)

_DETECTOR_VERSION = "local-visual-detection-v6"


class VisualSensitiveContentDetectionService:
    """Detect sensitive visual regions without persisting plaintext page images."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        storage: DocumentStorage,
        page_image_provider: DocumentPageImageProvider,
        qr_detector: QrCodeDetector,
        photo_detector: PhotographDetector,
        signature_detector: SignatureDetector,
    ) -> None:
        self._session = session
        self._storage = storage
        self._page_image_provider = page_image_provider
        self._qr_detector = qr_detector
        self._photo_detector = photo_detector
        self._signature_detector = signature_detector

    async def process_job(
        self,
        job_id: UUID,
    ) -> VisualDetectionRun:
        """Run local visual detectors over protected document page renders."""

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
        job.progress_percent = 70

        await self._session.commit()

        protected_storage_key: str | None = None
        page_images: dict[int, Image.Image] = {}

        try:
            page_numbers = set(
                range(
                    1,
                    document.page_count + 1,
                )
            )

            page_images = await self._page_image_provider.load_pages(
                document=document,
                page_numbers=page_numbers,
            )

            text_by_page = await self._load_recognized_text(document.id)
            detections: list[VisualDetectionCandidate] = []

            for page_number, image in sorted(page_images.items()):
                rgb_array = np.asarray(
                    image,
                    dtype=np.uint8,
                )

                grayscale = cv2.cvtColor(
                    rgb_array,
                    cv2.COLOR_RGB2GRAY,
                )

                qr_detections = self._qr_detector.detect(
                    grayscale,
                    page_number=page_number,
                )

                if not qr_detections:
                    qr_detections = detect_qr_fallback(
                        grayscale,
                        page_number=page_number,
                        document_type=getattr(
                            document,
                            "document_type",
                            None,
                        ),
                    )

                detections.extend(qr_detections)

                detections.extend(
                    self._photo_detector.detect(
                        rgb_array,
                        page_number=page_number,
                    )
                )

                signature_candidates = self._signature_detector.detect(
                    rgb_array,
                    page_number=page_number,
                )
                detections.extend(
                    exclude_recognized_printed_text(
                        rgb_array,
                        signature_candidates,
                        text_by_page.get(page_number, []),
                    )
                )

            completed_at = utc_now()
            run_id = uuid4()

            protected_manifest = VisualDetectionManifest(
                document_id=document.id,
                run_id=run_id,
                detections=detections,
            )

            protected_bytes = json.dumps(
                protected_manifest.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")

            protected_storage_key = await self._storage.put(protected_bytes)

            run = VisualDetectionRun(
                id=run_id,
                document_id=document.id,
                schema_version=protected_manifest.schema_version,
                detector_version=_DETECTOR_VERSION,
                region_count=len(detections),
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
                    kind=ArtifactKind.VISUAL_DETECTION_MANIFEST,
                    storage_key=protected_storage_key,
                    media_type="application/json",
                    byte_size=len(protected_bytes),
                    sha256_hex=sha256(protected_bytes).hexdigest(),
                    page_number=None,
                )
            )

            for detection in detections:
                self._session.add(
                    DetectedVisualRegion(
                        run_id=run.id,
                        page_number=detection.page_number,
                        region_type=detection.region_type.value,
                        confidence=detection.confidence,
                        bbox_x0=detection.bbox.x0,
                        bbox_y0=detection.bbox.y0,
                        bbox_x1=detection.bbox.x1,
                        bbox_y1=detection.bbox.y1,
                        detector_source=detection.source.value,
                    )
                )

            job.status = ProcessingJobStatus.QUEUED
            job.stage = ProcessingStage.DETECTION
            job.progress_percent = 75
            job.failure_code = None

            await self._session.commit()

            await self._session.refresh(
                run,
                attribute_names=["regions"],
            )

            logger.info(
                "visual_detection_completed",
                extra={
                    "document_id": str(document.id),
                    "job_id": str(job.id),
                    "region_count": len(detections),
                    "detector_version": _DETECTOR_VERSION,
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
                        "visual_detection_manifest_cleanup_failed",
                        extra={
                            "job_id": str(job_id),
                        },
                    )

            failure_code = exc.code if isinstance(exc, AppError) else "visual_detection_failed"

            await self._mark_failed(
                job_id,
                failure_code,
            )

            if isinstance(exc, AppError):
                raise

            raise AppError(
                code="visual_detection_failed",
                message=("The document could not complete local visual detection."),
                status_code=500,
            ) from exc

        finally:
            self._page_image_provider.close_pages(page_images)

    async def _load_recognized_text(
        self,
        document_id: UUID,
    ) -> dict[int, list[ExtractedTextSpan]]:
        """Read protected OCR-enriched geometry for signature false-positive filtering.

        No additional OCR inference occurs here. Missing legacy extraction
        artifacts retain the existing detector behavior.
        """
        result = await self._session.execute(
            select(DocumentArtifact).where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.kind == ArtifactKind.EXTRACTION_MANIFEST,
            )
        )
        artifact = result.scalar_one_or_none()
        if artifact is None:
            return {}

        payload = await self._storage.read(artifact.storage_key)
        manifest = ExtractionManifest.model_validate_json(payload)
        return {page.page_number: page.text_spans for page in manifest.pages}

    async def get_latest_run(
        self,
        document_id: UUID,
    ) -> VisualDetectionRun:
        """Return the latest persisted visual detection run for a document."""

        result = await self._session.execute(
            select(VisualDetectionRun)
            .where(VisualDetectionRun.document_id == document_id)
            .order_by(VisualDetectionRun.completed_at.desc())
            .limit(1)
        )

        run = result.scalar_one_or_none()

        if run is None:
            raise ResourceNotFoundError("visual_detection_run")

        await self._session.refresh(
            run,
            attribute_names=["regions"],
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
                "visual_detection_failure_state_update_failed",
                extra={
                    "job_id": str(job_id),
                },
            )
