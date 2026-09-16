"""Purpose-aware privacy policy contracts."""

from __future__ import annotations

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from mask_vault.modules.ingestion.types import SharingPurpose


class PolicyAction(StrEnum):
    """Action proposed by the privacy policy engine."""

    RETAIN = "retain"
    REDACT = "redact"
    REVIEW = "review"


class PolicySubjectKind(StrEnum):
    """Kind of detected subject evaluated by policy."""

    ENTITY = "entity"
    VISUAL_REGION = "visual_region"


class PolicyDecision(BaseModel):
    """One deterministic purpose-aware privacy decision."""

    subject_id: UUID
    page_number: int = Field(ge=1)
    confidence: float = Field(ge=0.0, le=1.0)

    sharing_purpose: SharingPurpose
    subject_kind: PolicySubjectKind
    subject_type: str

    action: PolicyAction
    rule_id: str
    rationale: str


class PolicyEvaluationResult(BaseModel):
    """Purpose-aware decisions produced for one document."""

    document_id: UUID
    sharing_purpose: SharingPurpose
    decisions: list[PolicyDecision] = Field(default_factory=list)