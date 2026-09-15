"""Add visual detection persistence.

Revision ID: 06e788fde1a7
Revises: 20260914_0005
Create Date: 2026-09-15
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "06e788fde1a7"
down_revision: str | None = "20260914_0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ARTIFACT_KINDS = (
    "extraction_manifest",
    "page_render",
    "detection_manifest",
    "visual_detection_manifest",
)


def upgrade() -> None:
    op.drop_constraint(
        "document_artifact_kind",
        "document_artifacts",
        type_="check",
    )

    artifact_values = ", ".join(f"'{value}'" for value in _ARTIFACT_KINDS)

    op.create_check_constraint(
        "document_artifact_kind",
        "document_artifacts",
        f"kind IN ({artifact_values})",
    )

    op.create_table(
        "visual_detection_runs",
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
            "schema_version",
            sa.String(length=16),
            nullable=False,
        ),
        sa.Column(
            "detector_version",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "region_count",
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
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index(
        "ix_visual_detection_runs_document_id",
        "visual_detection_runs",
        ["document_id"],
        unique=False,
    )

    op.create_table(
        "detected_visual_regions",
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
            "page_number",
            sa.Integer(),
            nullable=False,
        ),
        sa.Column(
            "region_type",
            sa.String(length=64),
            nullable=False,
        ),
        sa.Column(
            "confidence",
            sa.Float(),
            nullable=False,
        ),
        sa.Column(
            "bbox_x0",
            sa.Float(),
            nullable=False,
        ),
        sa.Column(
            "bbox_y0",
            sa.Float(),
            nullable=False,
        ),
        sa.Column(
            "bbox_x1",
            sa.Float(),
            nullable=False,
        ),
        sa.Column(
            "bbox_y1",
            sa.Float(),
            nullable=False,
        ),
        sa.Column(
            "detector_source",
            sa.String(length=64),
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
            ["visual_detection_runs.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index(
        "ix_detected_visual_regions_run_id",
        "detected_visual_regions",
        ["run_id"],
        unique=False,
    )

    op.create_index(
        "ix_detected_visual_regions_region_type",
        "detected_visual_regions",
        ["region_type"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_detected_visual_regions_region_type",
        table_name="detected_visual_regions",
    )

    op.drop_index(
        "ix_detected_visual_regions_run_id",
        table_name="detected_visual_regions",
    )

    op.drop_table("detected_visual_regions")

    op.drop_index(
        "ix_visual_detection_runs_document_id",
        table_name="visual_detection_runs",
    )

    op.drop_table("visual_detection_runs")

    op.execute(
        "DELETE FROM document_artifacts "
        "WHERE kind = 'visual_detection_manifest'"
    )

    op.drop_constraint(
        "document_artifact_kind",
        "document_artifacts",
        type_="check",
    )

    previous_values = ", ".join(
        f"'{value}'"
        for value in _ARTIFACT_KINDS
        if value != "visual_detection_manifest"
    )

    op.create_check_constraint(
        "document_artifact_kind",
        "document_artifacts",
        f"kind IN ({previous_values})",
    )