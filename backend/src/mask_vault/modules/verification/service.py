"""Independent sanitized-output verification orchestration."""

from __future__ import annotations

from datetime import UTC, datetime
from logging import getLogger
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from mask_vault.core.exceptions import (
    AppError,
    ResourceNotFoundError,
)
from mask_vault.models.artifact import (
    ArtifactKind,
    DocumentArtifact,
)
from mask_vault.models.detection import DetectedEntity
from mask_vault.models.job import ProcessingJob
from mask_vault.models.policy import (
    PolicyDecisionRecord,
    PolicyEvaluationRun,
)
from mask_vault.models.review import HumanReviewRun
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
from mask_vault.modules.verification.types import (
    VerificationRegion,
    VerificationResult,
)
from mask_vault.modules.verification.verifier import (
    SanitizedDocumentVerificationError,
    SanitizedDocumentVerifier,
)

logger = getLogger(__name__)


class SanitizedDocumentVerificationService:
    """Fail closed unless the protected sanitized artifact verifies."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        storage: DocumentStorage,
        verifier: SanitizedDocumentVerifier,
    ) -> None:
        self._session = session
        self._storage = storage
        self._verifier = verifier

    async def process_job(
        self,
        job_id: UUID,
    ) -> VerificationResult:
        """Verify sanitized output and complete the document lifecycle."""

        job = await self._load_job(
            job_id
        )

        document = job.document

        if document.deleted_at is not None:
            raise AppError(
                code="document_unavailable",
                message=(
                    "The document is no longer available "
                    "for verification."
                ),
                status_code=409,
            )

        if (
            job.stage
            != ProcessingStage.VERIFICATION
        ):
            raise AppError(
                code="invalid_verification_stage",
                message=(
                    "The processing job is not ready "
                    "for sanitized-output verification."
                ),
                status_code=409,
            )

        job.status = ProcessingJobStatus.RUNNING
        job.progress_percent = 95
        job.failure_code = None

        await self._session.commit()

        try:
            artifact = await self._load_sanitized_artifact(
                document.id
            )

            if artifact is None:
                raise AppError(
                    code="sanitized_document_missing",
                    message=(
                        "No sanitized document artifact "
                        "is available for verification."
                    ),
                    status_code=409,
                )

            review_run = await self._load_latest_review(
                document.id
            )

            if review_run is None:
                raise AppError(
                    code="human_review_required",
                    message=(
                        "Sanitized-output verification "
                        "requires a completed human review."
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
                VerificationRegion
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
                        code="verification_decision_missing",
                        message=(
                            "A reviewed policy decision "
                            "could not be resolved."
                        ),
                        status_code=409,
                    )

                regions.append(
                    await self._resolve_region(
                        policy_run=policy_run,
                        policy_decision=policy_decision,
                    )
                )

            sanitized_bytes = await self._storage.read(
                artifact.storage_key
            )

            result = self._verifier.verify(
                content=sanitized_bytes,
                media_type=artifact.media_type,
                regions=regions,
                expected_sha256_hex=artifact.sha256_hex,
                expected_byte_size=artifact.byte_size,
                expected_page_count=document.page_count,
            )

            now = datetime.now(
                UTC
            )

            job.status = ProcessingJobStatus.COMPLETED
            job.stage = ProcessingStage.COMPLETE
            job.progress_percent = 100
            job.failure_code = None
            job.completed_at = now

            document.status = DocumentStatus.COMPLETED

            await self._session.commit()

            logger.info(
                "sanitized_document_verification_completed",
                extra={
                    "document_id": str(
                        document.id
                    ),
                    "job_id": str(
                        job.id
                    ),
                    "artifact_id": str(
                        artifact.id
                    ),
                    "verified_region_count": (
                        result.region_count
                    ),
                },
            )

            return result

        except Exception as exc:
            await self._session.rollback()

            failure_code = (
                exc.code
                if isinstance(
                    exc,
                    AppError,
                )
                else "sanitized_document_verification_failed"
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
                SanitizedDocumentVerificationError,
            ):
                raise AppError(
                    code="sanitized_document_verification_failed",
                    message=(
                        "The sanitized document failed "
                        "independent verification."
                    ),
                    status_code=409,
                ) from exc

            raise AppError(
                code="sanitized_document_verification_failed",
                message=(
                    "The sanitized document could not "
                    "complete independent verification."
                ),
                status_code=500,
            ) from exc

    async def _resolve_region(
        self,
        *,
        policy_run: PolicyEvaluationRun,
        policy_decision: PolicyDecisionRecord,
    ) -> VerificationRegion:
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
                    code="verification_subject_missing",
                    message=(
                        "The entity detection run required "
                        "for verification is unavailable."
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
                    code="verification_subject_missing",
                    message=(
                        "A reviewed entity could not be "
                        "resolved for verification."
                    ),
                    status_code=409,
                )

            if (
                entity.page_number
                != policy_decision.page_number
            ):
                raise AppError(
                    code="verification_subject_mismatch",
                    message=(
                        "Reviewed entity page metadata "
                        "does not match its detection."
                    ),
                    status_code=409,
                )

            return VerificationRegion(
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
                    code="verification_subject_missing",
                    message=(
                        "The visual detection run required "
                        "for verification is unavailable."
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
                    code="verification_subject_missing",
                    message=(
                        "A reviewed visual region could "
                        "not be resolved for verification."
                    ),
                    status_code=409,
                )

            if (
                visual_region.page_number
                != policy_decision.page_number
            ):
                raise AppError(
                    code="verification_subject_mismatch",
                    message=(
                        "Reviewed visual-region page metadata "
                        "does not match its detection."
                    ),
                    status_code=409,
                )

            return VerificationRegion(
                page_number=visual_region.page_number,
                bbox=NormalizedBoundingBox(
                    x0=visual_region.bbox_x0,
                    y0=visual_region.bbox_y0,
                    x1=visual_region.bbox_x1,
                    y1=visual_region.bbox_y1,
                ),
            )

        raise AppError(
            code="unsupported_verification_subject",
            message=(
                "The reviewed subject type cannot "
                "be independently verified."
            ),
            status_code=409,
        )

    async def _load_job(
        self,
        job_id: UUID,
    ) -> ProcessingJob:
        job = await self._session.get(
            ProcessingJob,
            job_id,
        )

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
                    "The reviewed policy evaluation "
                    "is unavailable."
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
            job = await self._session.get(
                ProcessingJob,
                job_id,
            )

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
                job.status = (
                    ProcessingJobStatus.CANCELLED
                )
                job.failure_code = (
                    "document_deleted"
                )
            else:
                job.status = (
                    ProcessingJobStatus.FAILED
                )
                job.failure_code = failure_code
                job.document.status = (
                    DocumentStatus.FAILED
                )

            await self._session.commit()

        except Exception:
            await self._session.rollback()

            logger.exception(
                "verification_failure_state_update_failed",
                extra={
                    "job_id": str(
                        job_id
                    ),
                },
            )
