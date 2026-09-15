"""Persistence models for purpose-aware privacy policy evaluation."""

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from mask_vault.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from mask_vault.models.document import Document


class PolicyEvaluationRun(TimestampMixin, Base):
    """One completed purpose-aware policy evaluation for a document."""

    __tablename__ = "policy_evaluation_runs"

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey(
            "documents.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    entity_detection_run_id: Mapped[UUID | None] = mapped_column(
        ForeignKey(
            "entity_detection_runs.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    visual_detection_run_id: Mapped[UUID | None] = mapped_column(
        ForeignKey(
            "visual_detection_runs.id",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )

    schema_version: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="1.0",
    )

    policy_version: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    sharing_purpose: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    decision_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    retain_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    redact_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    review_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    processing_duration_ms: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    completed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    document: Mapped["Document"] = relationship()

    decisions: Mapped[list["PolicyDecisionRecord"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class PolicyDecisionRecord(TimestampMixin, Base):
    """Auditable non-sensitive policy decision for one detected subject."""

    __tablename__ = "policy_decisions"

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    run_id: Mapped[UUID] = mapped_column(
        ForeignKey(
            "policy_evaluation_runs.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    subject_id: Mapped[UUID] = mapped_column(
        nullable=False,
        index=True,
    )

    subject_kind: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        index=True,
    )

    subject_type: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    page_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    action: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        index=True,
    )

    rule_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
    )

    rationale: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    run: Mapped["PolicyEvaluationRun"] = relationship(
        back_populates="decisions",
    )