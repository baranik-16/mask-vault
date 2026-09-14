"""Add OCR processing stage.

Revision ID: 20260914_0004
Revises: 9b028d806fea
Create Date: 2026-09-14
"""

from collections.abc import Sequence

from alembic import op

revision: str = "20260914_0004"
down_revision: str | None = "9b028d806fea"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ALLOWED_STAGES = (
    "preprocessing",
    "extraction",
    "ocr",
    "detection",
    "policy_evaluation",
    "human_review",
    "redaction",
    "verification",
    "complete",
)


def upgrade() -> None:
    op.drop_constraint("processing_stage", "processing_jobs", type_="check")
    values = ", ".join(f"'{value}'" for value in _ALLOWED_STAGES)
    op.create_check_constraint(
        "processing_stage",
        "processing_jobs",
        f"stage IN ({values})",
    )


def downgrade() -> None:
    op.execute(
        "UPDATE processing_jobs SET stage = 'detection' WHERE stage = 'ocr'"
    )
    op.drop_constraint("processing_stage", "processing_jobs", type_="check")
    values = ", ".join(
        f"'{value}'" for value in _ALLOWED_STAGES if value != "ocr"
    )
    op.create_check_constraint(
        "processing_stage",
        "processing_jobs",
        f"stage IN ({values})",
    )
