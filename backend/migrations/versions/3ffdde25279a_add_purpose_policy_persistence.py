"""Add purpose-aware policy persistence.

Revision ID: 3ffdde25279a
Revises: 06e788fde1a7
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "3ffdde25279a"
down_revision: str | None = "06e788fde1a7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create policy evaluation runs and auditable policy decisions."""

    op.create_table(
        "policy_evaluation_runs",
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
            "entity_detection_run_id",
            sa.Uuid(),
            nullable=True,
        ),
        sa.Column(
            "visual_detection_run_id",
            sa.Uuid(),
            nullable=True,
        ),
        sa.Column(
            "schema_version",
            sa.String(length=16),
            nullable=False,
        ),
        sa.Column(
            "policy_version",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "sharing_purpose",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "decision_count",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "retain_count",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "redact_count",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "review_count",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "processing_duration_ms",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "completed_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["entity_detection_run_id"],
            ["entity_detection_runs.id"],
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["visual_detection_run_id"],
            ["visual_detection_runs.id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index(
        op.f("ix_policy_evaluation_runs_document_id"),
        "policy_evaluation_runs",
        ["document_id"],
        unique=False,
    )

    op.create_index(
        op.f("ix_policy_evaluation_runs_entity_detection_run_id"),
        "policy_evaluation_runs",
        ["entity_detection_run_id"],
        unique=False,
    )

    op.create_index(
        op.f("ix_policy_evaluation_runs_visual_detection_run_id"),
        "policy_evaluation_runs",
        ["visual_detection_run_id"],
        unique=False,
    )

    op.create_index(
        op.f("ix_policy_evaluation_runs_sharing_purpose"),
        "policy_evaluation_runs",
        ["sharing_purpose"],
        unique=False,
    )

    op.create_table(
        "policy_decisions",
        sa.Column(
            "id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "run_id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "subject_id",
            sa.Uuid(),
            nullable=False,
        ),
        sa.Column(
            "subject_kind",
            sa.String(length=32),
            nullable=False,
        ),
        sa.Column(
            "subject_type",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "page_number",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "confidence",
            sa.Float(),
            nullable=False,
        ),
        sa.Column(
            "action",
            sa.String(length=16),
            nullable=False,
        ),
        sa.Column(
            "rule_id",
            sa.String(length=128),
            nullable=False,
        ),
        sa.Column(
            "rationale",
            sa.Text(),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["policy_evaluation_runs.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index(
        op.f("ix_policy_decisions_run_id"),
        "policy_decisions",
        ["run_id"],
        unique=False,
    )

    op.create_index(
        op.f("ix_policy_decisions_subject_id"),
        "policy_decisions",
        ["subject_id"],
        unique=False,
    )

    op.create_index(
        op.f("ix_policy_decisions_subject_kind"),
        "policy_decisions",
        ["subject_kind"],
        unique=False,
    )

    op.create_index(
        op.f("ix_policy_decisions_subject_type"),
        "policy_decisions",
        ["subject_type"],
        unique=False,
    )

    op.create_index(
        op.f("ix_policy_decisions_action"),
        "policy_decisions",
        ["action"],
        unique=False,
    )


def downgrade() -> None:
    """Remove purpose-aware policy persistence."""

    op.drop_index(
        op.f("ix_policy_decisions_action"),
        table_name="policy_decisions",
    )
    op.drop_index(
        op.f("ix_policy_decisions_subject_type"),
        table_name="policy_decisions",
    )
    op.drop_index(
        op.f("ix_policy_decisions_subject_kind"),
        table_name="policy_decisions",
    )
    op.drop_index(
        op.f("ix_policy_decisions_subject_id"),
        table_name="policy_decisions",
    )
    op.drop_index(
        op.f("ix_policy_decisions_run_id"),
        table_name="policy_decisions",
    )

    op.drop_table(
        "policy_decisions"
    )

    op.drop_index(
        op.f("ix_policy_evaluation_runs_sharing_purpose"),
        table_name="policy_evaluation_runs",
    )
    op.drop_index(
        op.f("ix_policy_evaluation_runs_visual_detection_run_id"),
        table_name="policy_evaluation_runs",
    )
    op.drop_index(
        op.f("ix_policy_evaluation_runs_entity_detection_run_id"),
        table_name="policy_evaluation_runs",
    )
    op.drop_index(
        op.f("ix_policy_evaluation_runs_document_id"),
        table_name="policy_evaluation_runs",
    )

    op.drop_table(
        "policy_evaluation_runs"
    )