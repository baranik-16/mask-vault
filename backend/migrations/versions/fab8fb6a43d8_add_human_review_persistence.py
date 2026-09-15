"""Add human review persistence.

Revision ID: fab8fb6a43d8
Revises: 3ffdde25279a
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "fab8fb6a43d8"
down_revision: str | None = "3ffdde25279a"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create human review run and decision tables."""

    op.create_table(
        "human_review_runs",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "document_id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "policy_evaluation_run_id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "decision_count",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "override_count",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "completed_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["policy_evaluation_run_id"],
            ["policy_evaluation_runs.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index(
        op.f("ix_human_review_runs_document_id"),
        "human_review_runs",
        ["document_id"],
        unique=False,
    )

    op.create_index(
        op.f(
            "ix_human_review_runs_policy_evaluation_run_id",
        ),
        "human_review_runs",
        ["policy_evaluation_run_id"],
        unique=False,
    )

    op.create_table(
        "human_review_decisions",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "review_run_id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "policy_decision_id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "proposed_action",
            sa.String(length=16),
            nullable=False,
        ),
        sa.Column(
            "final_action",
            sa.String(length=16),
            nullable=False,
        ),
        sa.Column(
            "was_overridden",
            sa.Boolean(),
            nullable=False,
        ),
        sa.Column(
            "note",
            sa.Text(),
            nullable=True,
        ),
        sa.ForeignKeyConstraint(
            ["policy_decision_id"],
            ["policy_decisions.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["review_run_id"],
            ["human_review_runs.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index(
        op.f(
            "ix_human_review_decisions_final_action",
        ),
        "human_review_decisions",
        ["final_action"],
        unique=False,
    )

    op.create_index(
        op.f(
            "ix_human_review_decisions_policy_decision_id",
        ),
        "human_review_decisions",
        ["policy_decision_id"],
        unique=False,
    )

    op.create_index(
        op.f(
            "ix_human_review_decisions_review_run_id",
        ),
        "human_review_decisions",
        ["review_run_id"],
        unique=False,
    )


def downgrade() -> None:
    """Remove human review persistence."""

    op.drop_index(
        op.f(
            "ix_human_review_decisions_review_run_id",
        ),
        table_name="human_review_decisions",
    )

    op.drop_index(
        op.f(
            "ix_human_review_decisions_policy_decision_id",
        ),
        table_name="human_review_decisions",
    )

    op.drop_index(
        op.f(
            "ix_human_review_decisions_final_action",
        ),
        table_name="human_review_decisions",
    )

    op.drop_table(
        "human_review_decisions",
    )

    op.drop_index(
        op.f(
            "ix_human_review_runs_policy_evaluation_run_id",
        ),
        table_name="human_review_runs",
    )

    op.drop_index(
        op.f("ix_human_review_runs_document_id"),
        table_name="human_review_runs",
    )

    op.drop_table(
        "human_review_runs",
    )