"""Review endpoint handoff tests."""

from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi import BackgroundTasks

from mask_vault.api.v1.endpoints import documents
from mask_vault.modules.policy.types import PolicyAction
from mask_vault.modules.review.types import (
    ReviewDecisionInput,
    ReviewSubmission,
)


@pytest.mark.asyncio
async def test_review_submission_schedules_redaction_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    policy_run_id = uuid4()
    policy_decision_id = uuid4()
    redaction_job_id = uuid4()

    submission = ReviewSubmission(
        policy_evaluation_run_id=policy_run_id,
        decisions=[
            ReviewDecisionInput(
                policy_decision_id=policy_decision_id,
                final_action=PolicyAction.RETAIN,
            )
        ],
    )

    review = object()
    expected_response = object()

    submitted: list[
        tuple[
            object,
            object,
        ]
    ] = []

    class FakeReviewService:
        def __init__(
            self,
            *,
            session: object,
        ) -> None:
            self._session = session

        async def submit(
            self,
            *,
            document_id: object,
            submission: object,
        ) -> object:
            submitted.append(
                (
                    document_id,
                    submission,
                )
            )
            return review

    class FakeReviewResponse:
        @staticmethod
        def model_validate(
            value: object,
        ) -> object:
            assert value is review
            return expected_response

    class FakeSession:
        async def scalar(
            self,
            statement: object,
        ) -> object:
            assert statement is not None
            return redaction_job_id

    async def fake_process_document_job(
        job_id: object,
    ) -> None:
        del job_id

    monkeypatch.setattr(
        documents,
        "HumanReviewService",
        FakeReviewService,
    )

    monkeypatch.setattr(
        documents,
        "HumanReviewRunResponse",
        FakeReviewResponse,
    )

    monkeypatch.setattr(
        documents,
        "process_document_job",
        fake_process_document_job,
    )

    background_tasks = BackgroundTasks()

    response = await documents.submit_document_review(
        document_id=document_id,
        submission=submission,
        background_tasks=background_tasks,
        session=FakeSession(),
    )

    assert response is expected_response

    assert submitted == [
        (
            document_id,
            submission,
        )
    ]

    assert len(
        background_tasks.tasks
    ) == 1

    task = background_tasks.tasks[0]

    assert (
        task.func
        is fake_process_document_job
    )

    assert task.args == (
        redaction_job_id,
    )
