"""Safe API contracts for purpose-aware privacy decisions."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class PolicyDecisionResponse(BaseModel):
    """One non-sensitive purpose-aware policy decision."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    subject_id: UUID
    subject_kind: str
    subject_type: str

    page_number: int
    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    action: str
    rule_id: str
    rationale: str


class PolicyEvaluationRunResponse(BaseModel):
    """Latest purpose-aware policy evaluation for a document."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID

    entity_detection_run_id: UUID | None
    visual_detection_run_id: UUID | None

    schema_version: str
    policy_version: str
    sharing_purpose: str

    decision_count: int
    retain_count: int
    redact_count: int
    review_count: int

    processing_duration_ms: int
    completed_at: datetime

    decisions: list[PolicyDecisionResponse]