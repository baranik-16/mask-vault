"""Permanent redaction orchestration service."""

from __future__ import annotations

from hashlib import sha256
from logging import getLogger
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from mask_vault.core.exceptions import AppError, ResourceNotFoundError
from mask_vault.models.artifact import ArtifactKind, DocumentArtifact
from mask_vault.models.detection import DetectedEntity
from mask_vault.models.job import ProcessingJob
from mask_vault.models.policy import (
    PolicyDecisionRecord,
    PolicyEvaluationRun,
)
from mask_vault.models.review import (
    HumanReviewRun,
)
from mask_vault.models.vision import DetectedVisualRegion
from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.ingestion.storage import DocumentStorage
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    ProcessingJobStatus,
    ProcessingStage,
)
from mask_vault.modules.policy.types import (
    PolicyAction,
    PolicySubjectKind,
)
from mask_vault.modules.redaction.engine import (
    PermanentRedactionEngine,
    PermanentRedactionError,
)
from mask_vault.modules.redaction.types import RedactionRegion

logger = getLogger(__name__)

_IMAGE_MEDIA_TYPES = frozenset({"image/png", "image/jpeg", "image/jpg"})


class PermanentRedactionService:
    """Create one encrypted permanently sanitized document artifact."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        storage: DocumentStorage,
        engine: PermanentRedactionEngine,
    ) -> None:
        self._session = session
        self._storage = storage
        self._engine = engine

    async def process_job(
        self,
        job_id: UUID,
    ) -> DocumentArtifact:
        """Apply the completed human review to the source document."""

        job = await self._load_job(
            job_id
        )
        document = job.document
        document_id = document.id

        if document.deleted_at is not None:
            raise AppError(
                code="document_unavailable",
                message=(
                    "The document is no longer available for processing."
                ),
                status_code=409,
            )

        existing_artifact = (
            await self._load_sanitized_artifact(
                document.id
            )
        )

        if existing_artifact is not None:
            if (
                job.stage
                == ProcessingStage.REDACTION
            ):
                job.status = ProcessingJobStatus.QUEUED
                job.stage = ProcessingStage.VERIFICATION
                job.progress_percent = 95
                job.failure_code = None

                document.status = DocumentStatus.PROCESSING

                await self._session.commit()

                logger.info(
                    "permanent_redaction_artifact_reused",
                    extra={
                        "document_id": str(
                            document.id
                        ),
                        "job_id": str(
                            job.id
                        ),
                        "artifact_id": str(
                            existing_artifact.id
                        ),
                    },
                )

            elif (
                job.stage
                not in {
                    ProcessingStage.VERIFICATION,
                    ProcessingStage.COMPLETE,
                }
            ):
                raise AppError(
                    code="invalid_redaction_stage",
                    message=(
                        "The processing job is not ready "
                        "for permanent redaction."
                    ),
                    status_code=409,
                )

            return existing_artifact

        if (
            job.stage
            != ProcessingStage.REDACTION
        ):
            raise AppError(
                code="invalid_redaction_stage",
                message=(
                    "The processing job is not ready for permanent redaction."
                ),
                status_code=409,
            )

        if document.storage_key is None:
            raise AppError(
                code="source_document_missing",
                message=(
                    "The protected source document is unavailable."
                ),
                status_code=409,
            )

        job.status = ProcessingJobStatus.RUNNING
        job.progress_percent = 90
        job.failure_code = None

        await self._session.commit()

        created_storage_key: str | None = None

        try:
            review_run = await self._load_latest_review(
                document.id
            )

            if review_run is None:
                raise AppError(
                    code="human_review_required",
                    message=(
                        "Permanent redaction requires a completed human review."
                    ),
                    status_code=409,
                )

            policy_run = await self._load_policy_run(
                review_run.policy_evaluation_run_id
            )

            policy_decisions = {
                decision.id: decision
                for decision in policy_run.decisions
            }

            regions: list[
                RedactionRegion
            ] = []

            for review_decision in review_run.decisions:
                if (
                    PolicyAction(
                        review_decision.final_action
                    )
                    != PolicyAction.REDACT
                ):
                    continue

                policy_decision = policy_decisions.get(
                    review_decision.policy_decision_id
                )

                if policy_decision is None:
                    raise AppError(
                        code="redaction_decision_missing",
                        message=(
                            "A reviewed policy decision could not be resolved."
                        ),
                        status_code=409,
                    )

                region = await self._resolve_region(
                    policy_run=policy_run,
                    policy_decision=policy_decision,
                )

                regions.append(
                    region
                )

            if document.media_type.strip().lower() in _IMAGE_MEDIA_TYPES:
                source_bytes = await self._load_normalized_image_page(document_id)
            else:
                source_bytes = await self._storage.read(document.storage_key)

            sanitized = self._engine.redact(
                content=source_bytes,
                media_type=document.media_type,
                regions=regions,
            )

            created_storage_key = await self._storage.put(
                sanitized.content
            )

            artifact = DocumentArtifact(
                id=uuid4(),
                document_id=document.id,
                kind=ArtifactKind.SANITIZED_DOCUMENT,
                storage_key=created_storage_key,
                media_type=sanitized.media_type,
                byte_size=len(
                    sanitized.content
                ),
                sha256_hex=sha256(
                    sanitized.content
                ).hexdigest(),
                page_number=None,
            )

            self._session.add(
                artifact
            )

            job.status = ProcessingJobStatus.QUEUED
            job.stage = ProcessingStage.VERIFICATION
            job.progress_percent = 95
            job.failure_code = None

            document.status = DocumentStatus.PROCESSING

            await self._session.commit()

            logger.info(
                "permanent_redaction_completed",
                extra={
                    "document_id": str(
                        document.id
                    ),
                    "job_id": str(
                        job.id
                    ),
                    "redaction_count": (
                        sanitized.redaction_count
                    ),
                    "artifact_id": str(
                        artifact.id
                    ),
                },
            )

            return artifact

        except Exception as exc:
            await self._session.rollback()

            if created_storage_key is not None:
                try:
                    await self._storage.delete(
                        created_storage_key
                    )
                except Exception:
                    logger.warning(
                        "redaction_artifact_cleanup_failed",
                        extra={
                            "job_id": str(
                                job_id
                            ),
                        },
                    )

            if isinstance(
                exc,
                IntegrityError,
            ):
                recovered_artifact: (
                    DocumentArtifact | None
                ) = None

                try:
                    recovered_artifact = (
                        await self._recover_concurrent_redaction(
                            job_id=job_id,
                            document_id=document_id,
                        )
                    )
                except Exception:
                    logger.exception(
                        "concurrent_redaction_recovery_failed",
                        extra={
                            "job_id": str(
                                job_id
                            ),
                        },
                    )

                if recovered_artifact is not None:
                    logger.info(
                        "concurrent_redaction_artifact_reused",
                        extra={
                            "document_id": str(
                                document_id
                            ),
                            "job_id": str(
                                job_id
                            ),
                            "artifact_id": str(
                                recovered_artifact.id
                            ),
                        },
                    )

                    return recovered_artifact

            failure_code = (
                exc.code
                if isinstance(
                    exc,
                    AppError,
                )
                else "permanent_redaction_failed"
            )

            await self._mark_failed(
                job_id,
                failure_code,
            )

            if isinstance(
                exc,
                AppError,
            ):
                raise

            if isinstance(
                exc,
                PermanentRedactionError,
            ):
                raise AppError(
                    code="permanent_redaction_failed",
                    message=(
                        "The document could not be permanently redacted."
                    ),
                    status_code=500,
                ) from exc

            raise AppError(
                code="permanent_redaction_failed",
                message=(
                    "The document could not complete permanent redaction."
                ),
                status_code=500,
            ) from exc

    async def _load_normalized_image_page(self, document_id: UUID) -> bytes:
        """Use the page raster that OCR/visual analysis actually inspected.

        ImagePageNormalizer applies EXIF orientation and may deskew the page.
        Redacting the originally uploaded pixels with coordinates from that
        normalized render can cover the wrong region or leave PII visible.
        The persisted PAGE_RENDER is our coordinate-system source of truth.
        """
        result = await self._session.execute(
            select(DocumentArtifact).where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.kind == ArtifactKind.PAGE_RENDER,
                DocumentArtifact.page_number == 1,
            )
        )
        render = result.scalar_one_or_none()
        if render is None or render.storage_key is None:
            raise AppError(
                code="normalized_image_missing",
                message="The normalized image required for redaction is unavailable.",
                status_code=409,
            )
        if render.media_type != "image/png":
            raise AppError(
                code="normalized_image_invalid",
                message="The normalized image has an unsupported media type.",
                status_code=409,
            )

        content = await self._storage.read(render.storage_key)
        if (
            len(content) != render.byte_size
            or sha256(content).hexdigest() != render.sha256_hex
        ):
            raise AppError(
                code="normalized_image_integrity_failed",
                message="The normalized image failed its integrity check.",
                status_code=409,
            )
        return content

    async def _resolve_region(
        self,
        *,
        policy_run: PolicyEvaluationRun,
        policy_decision: PolicyDecisionRecord,
    ) -> RedactionRegion:
        subject_kind = PolicySubjectKind(
            policy_decision.subject_kind
        )

        if (
            subject_kind
            == PolicySubjectKind.ENTITY
        ):
            if (
                policy_run.entity_detection_run_id
                is None
            ):
                raise AppError(
                    code="redaction_subject_missing",
                    message=(
                        "The entity detection run required for redaction is unavailable."
                    ),
                    status_code=409,
                )

            result = await self._session.execute(
                select(
                    DetectedEntity
                ).where(
                    DetectedEntity.id
                    == policy_decision.subject_id,
                    DetectedEntity.run_id
                    == policy_run.entity_detection_run_id,
                )
            )

            entity = result.scalar_one_or_none()

            if entity is None:
                raise AppError(
                    code="redaction_subject_missing",
                    message=(
                        "A reviewed entity could not be resolved for redaction."
                    ),
                    status_code=409,
                )

            return RedactionRegion(
                page_number=entity.page_number,
                bbox=NormalizedBoundingBox(
                    x0=entity.bbox_x0,
                    y0=entity.bbox_y0,
                    x1=entity.bbox_x1,
                    y1=entity.bbox_y1,
                ),
            )

        if (
            subject_kind
            == PolicySubjectKind.VISUAL_REGION
        ):
            if (
                policy_run.visual_detection_run_id
                is None
            ):
                raise AppError(
                    code="redaction_subject_missing",
                    message=(
                        "The visual detection run required for redaction is unavailable."
                    ),
                    status_code=409,
                )

            result = await self._session.execute(
                select(
                    DetectedVisualRegion
                ).where(
                    DetectedVisualRegion.id
                    == policy_decision.subject_id,
                    DetectedVisualRegion.run_id
                    == policy_run.visual_detection_run_id,
                )
            )

            visual_region = (
                result.scalar_one_or_none()
            )

            if visual_region is None:
                raise AppError(
                    code="redaction_subject_missing",
                    message=(
                        "A reviewed visual region could not be resolved for redaction."
                    ),
                    status_code=409,
                )

            return RedactionRegion(
                page_number=visual_region.page_number,
                bbox=NormalizedBoundingBox(
                    x0=visual_region.bbox_x0,
                    y0=visual_region.bbox_y0,
                    x1=visual_region.bbox_x1,
                    y1=visual_region.bbox_y1,
                ),
            )

        raise AppError(
            code="unsupported_redaction_subject",
            message=(
                "The reviewed subject type cannot be permanently redacted."
            ),
            status_code=409,
        )

    async def _load_job(
        self,
        job_id: UUID,
    ) -> ProcessingJob:
        result = await self._session.execute(
            select(
                ProcessingJob
            ).where(
                ProcessingJob.id
                == job_id
            )
        )

        job = result.scalar_one_or_none()

        if job is None:
            raise ResourceNotFoundError(
                "processing_job"
            )

        await self._session.refresh(
            job,
            attribute_names=[
                "document"
            ],
        )

        return job

    async def _recover_concurrent_redaction(
        self,
        *,
        job_id: UUID,
        document_id: UUID,
    ) -> DocumentArtifact | None:
        artifact = await self._load_sanitized_artifact(
            document_id
        )

        if artifact is None:
            return None

        job = await self._load_job(
            job_id
        )

        if (
            job.document.deleted_at is not None
            or job.status
            == ProcessingJobStatus.CANCELLED
        ):
            return None

        if (
            job.stage
            == ProcessingStage.VERIFICATION
        ):
            return artifact

        if (
            job.stage
            == ProcessingStage.COMPLETE
            and job.status
            == ProcessingJobStatus.COMPLETED
        ):
            return artifact

        return None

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

    async def _load_latest_review(
        self,
        document_id: UUID,
    ) -> HumanReviewRun | None:
        result = await self._session.execute(
            select(
                HumanReviewRun
            )
            .options(
                selectinload(
                    HumanReviewRun.decisions
                )
            )
            .where(
                HumanReviewRun.document_id
                == document_id
            )
            .order_by(
                HumanReviewRun.completed_at.desc()
            )
            .limit(1)
        )

        return result.scalar_one_or_none()

    async def _load_policy_run(
        self,
        policy_run_id: UUID,
    ) -> PolicyEvaluationRun:
        result = await self._session.execute(
            select(
                PolicyEvaluationRun
            )
            .options(
                selectinload(
                    PolicyEvaluationRun.decisions
                )
            )
            .where(
                PolicyEvaluationRun.id
                == policy_run_id
            )
        )

        policy_run = result.scalar_one_or_none()

        if policy_run is None:
            raise AppError(
                code="policy_evaluation_missing",
                message=(
                    "The reviewed policy evaluation is unavailable."
                ),
                status_code=409,
            )

        return policy_run

    async def _mark_failed(
        self,
        job_id: UUID,
        failure_code: str,
    ) -> None:
        try:
            result = await self._session.execute(
                select(
                    ProcessingJob
                ).where(
                    ProcessingJob.id
                    == job_id
                )
            )

            job = result.scalar_one_or_none()

            if job is None:
                return

            await self._session.refresh(
                job,
                attribute_names=[
                    "document"
                ],
            )

            if (
                job.document.deleted_at
                is not None
            ):
                job.status = ProcessingJobStatus.CANCELLED
                job.failure_code = "document_deleted"
            else:
                job.status = ProcessingJobStatus.FAILED
                job.failure_code = failure_code
                job.document.status = DocumentStatus.FAILED

            await self._session.commit()

        except Exception:
            await self._session.rollback()

            logger.exception(
                "permanent_redaction_failure_state_update_failed",
                extra={
                    "job_id": str(
                        job_id
                    ),
                },
            )
