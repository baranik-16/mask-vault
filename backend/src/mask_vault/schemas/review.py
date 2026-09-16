"""Safe API contracts for human review decisions."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from mask_vault.modules.review.types import ReviewSubmission


class HumanReviewDecisionResponse(BaseModel):
    """One human-confirmed privacy decision."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    policy_decision_id: UUID

    proposed_action: str
    final_action: str

    was_overridden: bool
    note: str | None


class HumanReviewRunResponse(BaseModel):
    """Completed human review for a document."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    policy_evaluation_run_id: UUID

    decision_count: int
    override_count: int

    completed_at: datetime

    decisions: list[HumanReviewDecisionResponse]


__all__ = [
    "HumanReviewDecisionResponse",
    "HumanReviewRunResponse",
    "ReviewSubmission",
]