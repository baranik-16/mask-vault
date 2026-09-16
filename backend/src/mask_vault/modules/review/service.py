"""Human review workflow service."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob
from mask_vault.models.policy import PolicyDecisionRecord, PolicyEvaluationRun
from mask_vault.models.review import HumanReviewDecision, HumanReviewRun
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    ProcessingJobStatus,
    ProcessingStage,
)
from mask_vault.modules.policy.types import PolicyAction
from mask_vault.modules.review.types import (
    ReviewDecisionInput,
    ReviewSubmission,
)


class HumanReviewValidationError(ValueError):
    """Raised when a human review submission is invalid."""


class HumanReviewConflictError(
    HumanReviewValidationError,
):
    """Raised when a policy evaluation was already reviewed."""


class HumanReviewService:
    """Validate and persist explicit human review decisions."""

    def __init__(
        self,
        session: AsyncSession,
    ) -> None:
        self._session = session

    async def submit(
        self,
        document_id: UUID,
        submission: ReviewSubmission,
    ) -> HumanReviewRun:
        """Persist one completed human review and queue redaction."""

        policy_run = await self._load_policy_run(
            submission.policy_evaluation_run_id,
        )

        if (
            policy_run is None
            or policy_run.document_id != document_id
        ):
            raise HumanReviewValidationError(
                "Policy evaluation was not found for this document.",
            )

        existing_review = await self._session.scalar(
            select(HumanReviewRun.id).where(
                HumanReviewRun.policy_evaluation_run_id
                == policy_run.id,
            ),
        )

        if existing_review is not None:
            raise HumanReviewConflictError(
                "This policy evaluation has already been reviewed.",
            )

        document = await self._session.get(
            Document,
            document_id,
        )

        if document is None:
            raise HumanReviewValidationError(
                "Document was not found.",
            )

        if document.status != DocumentStatus.AWAITING_REVIEW:
            raise HumanReviewValidationError(
                "Document is not awaiting human review.",
            )

        job = await self._load_review_job(
            document_id,
        )

        if job is None:
            raise HumanReviewValidationError(
                "No processing job is awaiting human review.",
            )

        submitted = self._validate_submission(
            policy_run.decisions,
            submission,
        )

        review_run = HumanReviewRun(
            document_id=document_id,
            policy_evaluation_run_id=policy_run.id,
            decision_count=len(policy_run.decisions),
            override_count=0,
            completed_at=datetime.now(UTC),
        )

        override_count = 0

        for policy_decision in policy_run.decisions:
            review_input = submitted[
                policy_decision.id
            ]

            proposed_action = PolicyAction(
                policy_decision.action,
            )

            was_overridden = (
                proposed_action
                != review_input.final_action
            )

            if was_overridden:
                override_count += 1

            review_run.decisions.append(
                HumanReviewDecision(
                    policy_decision_id=policy_decision.id,
                    proposed_action=proposed_action.value,
                    final_action=review_input.final_action.value,
                    was_overridden=was_overridden,
                    note=review_input.note,
                ),
            )

        review_run.override_count = override_count

        document.status = DocumentStatus.PROCESSING

        job.status = ProcessingJobStatus.QUEUED
        job.stage = ProcessingStage.REDACTION
        job.progress_percent = 90
        job.failure_code = None

        try:
            self._session.add(review_run)

            await self._session.commit()

            await self._session.refresh(
                review_run,
                attribute_names=["decisions"],
            )
        except Exception:
            await self._session.rollback()
            raise

        return review_run

    async def get_latest(
        self,
        document_id: UUID,
    ) -> HumanReviewRun | None:
        """Return the latest completed human review."""

        result = await self._session.execute(
            select(HumanReviewRun)
            .options(
                selectinload(
                    HumanReviewRun.decisions,
                ),
            )
            .where(
                HumanReviewRun.document_id
                == document_id,
            )
            .order_by(
                HumanReviewRun.completed_at.desc(),
            )
            .limit(1),
        )

        return result.scalar_one_or_none()

    async def _load_policy_run(
        self,
        policy_run_id: UUID,
    ) -> PolicyEvaluationRun | None:
        result = await self._session.execute(
            select(PolicyEvaluationRun)
            .options(
                selectinload(
                    PolicyEvaluationRun.decisions,
                ),
            )
            .where(
                PolicyEvaluationRun.id
                == policy_run_id,
            ),
        )

        return result.scalar_one_or_none()

    async def _load_review_job(
        self,
        document_id: UUID,
    ) -> ProcessingJob | None:
        result = await self._session.execute(
            select(ProcessingJob)
            .where(
                ProcessingJob.document_id
                == document_id,
                ProcessingJob.status
                == ProcessingJobStatus.AWAITING_REVIEW,
            )
            .order_by(
                ProcessingJob.created_at.desc(),
            )
            .limit(1),
        )

        return result.scalar_one_or_none()

    @staticmethod
    def _validate_submission(
        policy_decisions: list[PolicyDecisionRecord],
        submission: ReviewSubmission,
    ) -> dict[UUID, ReviewDecisionInput]:
        submitted: dict[
            UUID,
            ReviewDecisionInput,
        ] = {
            item.policy_decision_id: item
            for item in submission.decisions
        }

        if len(submitted) != len(
            submission.decisions,
        ):
            raise HumanReviewValidationError(
                "A policy decision was submitted more than once.",
            )

        expected_ids = {
            decision.id
            for decision in policy_decisions
        }

        submitted_ids = set(submitted)

        if submitted_ids != expected_ids:
            raise HumanReviewValidationError(
                "Every policy decision must be reviewed exactly once.",
            )

        for review_input in submission.decisions:
            if (
                review_input.final_action
                == PolicyAction.REVIEW
            ):
                raise HumanReviewValidationError(
                    "Review decisions must be resolved to retain or redact.",
                )

        return submitted