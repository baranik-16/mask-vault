"""Persistence models for human review decisions."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from mask_vault.models.base import Base


class HumanReviewRun(Base):
    """Completed human review for one policy evaluation."""

    __tablename__ = "human_review_runs"

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey(
            "documents.id",
            ondelete="CASCADE",
        ),
        index=True,
    )

    policy_evaluation_run_id: Mapped[UUID] = mapped_column(
        ForeignKey(
            "policy_evaluation_runs.id",
            ondelete="CASCADE",
        ),
        index=True,
    )

    decision_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    override_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    completed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    decisions: Mapped[list[HumanReviewDecision]] = relationship(
        back_populates="review_run",
        cascade="all, delete-orphan",
    )


class HumanReviewDecision(Base):
    """Human-confirmed action for one immutable policy decision."""

    __tablename__ = "human_review_decisions"

    id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    review_run_id: Mapped[UUID] = mapped_column(
        ForeignKey(
            "human_review_runs.id",
            ondelete="CASCADE",
        ),
        index=True,
    )

    policy_decision_id: Mapped[UUID] = mapped_column(
        ForeignKey(
            "policy_decisions.id",
            ondelete="CASCADE",
        ),
        index=True,
    )

    proposed_action: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
    )

    final_action: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        index=True,
    )

    was_overridden: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
    )

    note: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    review_run: Mapped[HumanReviewRun] = relationship(
        back_populates="decisions",
    )