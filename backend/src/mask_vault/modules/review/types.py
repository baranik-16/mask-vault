"""Human review workflow contracts."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from mask_vault.modules.policy.types import PolicyAction


class ReviewDecisionInput(BaseModel):
    """User-confirmed treatment for one policy decision."""

    policy_decision_id: UUID
    final_action: PolicyAction
    note: str | None = Field(
        default=None,
        max_length=500,
    )

    @field_validator("final_action")
    @classmethod
    def validate_final_action(
        cls,
        value: PolicyAction,
    ) -> PolicyAction:
        """Require the reviewer to resolve the decision."""

        if value == PolicyAction.REVIEW:
            raise ValueError(
                "Final action must be retain or redact.",
            )

        return value


class ReviewSubmission(BaseModel):
    """Explicit human confirmation for one policy evaluation."""

    policy_evaluation_run_id: UUID
    decisions: list[ReviewDecisionInput] = Field(
        min_length=1,
    )