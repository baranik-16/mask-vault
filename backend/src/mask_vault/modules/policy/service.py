"""Purpose-aware privacy policy evaluation service."""

from __future__ import annotations

from logging import getLogger
from time import perf_counter
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.exceptions import AppError, ResourceNotFoundError
from mask_vault.models.base import utc_now
from mask_vault.models.detection import EntityDetectionRun
from mask_vault.models.job import ProcessingJob
from mask_vault.models.policy import PolicyDecisionRecord, PolicyEvaluationRun
from mask_vault.models.vision import VisualDetectionRun
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    ProcessingJobStatus,
    ProcessingStage,
)
from mask_vault.modules.policy.evaluator import PurposePolicyEvaluator
from mask_vault.modules.policy.types import PolicyAction

logger = getLogger(__name__)

_POLICY_VERSION = "purpose-policy-v1"


class PurposePolicyService:
    """Evaluate and persist deterministic purpose-aware privacy decisions."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        evaluator: PurposePolicyEvaluator,
    ) -> None:
        self._session = session
        self._evaluator = evaluator

    async def process_job(
        self,
        job_id: UUID,
    ) -> PolicyEvaluationRun:
        """Evaluate the latest detections for the document attached to a job."""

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
        job.stage = ProcessingStage.POLICY_EVALUATION
        job.progress_percent = 80

        await self._session.commit()

        try:
            entity_run = await self._load_latest_entity_run(
                document.id
            )
            visual_run = await self._load_latest_visual_run(
                document.id
            )

            entities = (
                entity_run.entities
                if entity_run is not None
                else []
            )

            visual_regions = (
                visual_run.regions
                if visual_run is not None
                else []
            )

            evaluation = self._evaluator.evaluate(
                document_id=document.id,
                sharing_purpose=document.sharing_purpose,
                entities=entities,
                visual_regions=visual_regions,
            )

            retain_count = sum(
                decision.action == PolicyAction.RETAIN
                for decision in evaluation.decisions
            )
            redact_count = sum(
                decision.action == PolicyAction.REDACT
                for decision in evaluation.decisions
            )
            review_count = sum(
                decision.action == PolicyAction.REVIEW
                for decision in evaluation.decisions
            )

            run = PolicyEvaluationRun(
                id=uuid4(),
                document_id=document.id,
                entity_detection_run_id=(
                    entity_run.id
                    if entity_run is not None
                    else None
                ),
                visual_detection_run_id=(
                    visual_run.id
                    if visual_run is not None
                    else None
                ),
                schema_version="1.0",
                policy_version=_POLICY_VERSION,
                sharing_purpose=document.sharing_purpose.value,
                decision_count=len(evaluation.decisions),
                retain_count=retain_count,
                redact_count=redact_count,
                review_count=review_count,
                processing_duration_ms=max(
                    0,
                    round(
                        (perf_counter() - started)
                        * 1000
                    ),
                ),
                completed_at=utc_now(),
            )

            self._session.add(run)

            for decision in evaluation.decisions:
                self._session.add(
                    PolicyDecisionRecord(
                        run_id=run.id,
                        subject_id=decision.subject_id,
                        subject_kind=decision.subject_kind.value,
                        subject_type=decision.subject_type,
                        page_number=decision.page_number,
                        confidence=decision.confidence,
                        action=decision.action.value,
                        rule_id=decision.rule_id,
                        rationale=decision.rationale,
                    )
                )

            job.status = ProcessingJobStatus.AWAITING_REVIEW
            job.stage = ProcessingStage.HUMAN_REVIEW
            job.progress_percent = 85
            job.failure_code = None

            document.status = DocumentStatus.AWAITING_REVIEW

            await self._session.commit()

            await self._session.refresh(
                run,
                attribute_names=["decisions"],
            )

            logger.info(
                "purpose_policy_evaluation_completed",
                extra={
                    "document_id": str(document.id),
                    "job_id": str(job.id),
                    "decision_count": run.decision_count,
                    "retain_count": run.retain_count,
                    "redact_count": run.redact_count,
                    "review_count": run.review_count,
                    "policy_version": _POLICY_VERSION,
                },
            )

            return run

        except Exception as exc:
            await self._session.rollback()

            failure_code = (
                exc.code
                if isinstance(exc, AppError)
                else "policy_evaluation_failed"
            )

            await self._mark_failed(
                job_id,
                failure_code,
            )

            if isinstance(exc, AppError):
                raise

            raise AppError(
                code="policy_evaluation_failed",
                message=(
                    "The document could not complete "
                    "purpose-aware policy evaluation."
                ),
                status_code=500,
            ) from exc

    async def get_latest_run(
        self,
        document_id: UUID,
    ) -> PolicyEvaluationRun:
        """Return the latest policy evaluation for a document."""

        result = await self._session.execute(
            select(PolicyEvaluationRun)
            .where(
                PolicyEvaluationRun.document_id
                == document_id
            )
            .order_by(
                PolicyEvaluationRun.completed_at.desc()
            )
            .limit(1)
        )

        run = result.scalar_one_or_none()

        if run is None:
            raise ResourceNotFoundError(
                "policy_evaluation_run"
            )

        await self._session.refresh(
            run,
            attribute_names=["decisions"],
        )

        return run

    async def _load_job(
        self,
        job_id: UUID,
    ) -> ProcessingJob:
        result = await self._session.execute(
            select(ProcessingJob).where(
                ProcessingJob.id == job_id
            )
        )

        job = result.scalar_one_or_none()

        if job is None:
            raise ResourceNotFoundError(
                "processing_job"
            )

        await self._session.refresh(
            job,
            attribute_names=["document"],
        )

        return job

    async def _load_latest_entity_run(
        self,
        document_id: UUID,
    ) -> EntityDetectionRun | None:
        result = await self._session.execute(
            select(EntityDetectionRun)
            .where(
                EntityDetectionRun.document_id
                == document_id
            )
            .order_by(
                EntityDetectionRun.completed_at.desc()
            )
            .limit(1)
        )

        run = result.scalar_one_or_none()

        if run is not None:
            await self._session.refresh(
                run,
                attribute_names=["entities"],
            )

        return run

    async def _load_latest_visual_run(
        self,
        document_id: UUID,
    ) -> VisualDetectionRun | None:
        result = await self._session.execute(
            select(VisualDetectionRun)
            .where(
                VisualDetectionRun.document_id
                == document_id
            )
            .order_by(
                VisualDetectionRun.completed_at.desc()
            )
            .limit(1)
        )

        run = result.scalar_one_or_none()

        if run is not None:
            await self._session.refresh(
                run,
                attribute_names=["regions"],
            )

        return run

    async def _mark_failed(
        self,
        job_id: UUID,
        failure_code: str,
    ) -> None:
        try:
            result = await self._session.execute(
                select(ProcessingJob).where(
                    ProcessingJob.id == job_id
                )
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
                "policy_evaluation_failure_state_update_failed",
                extra={
                    "job_id": str(job_id),
                },
            )