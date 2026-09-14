"""normalize document analysis uniqueness

Revision ID: 9b028d806fea
Revises: 20260913_0002
Create Date: 2026-09-14 01:16:13.662524
"""

from collections.abc import Sequence

from alembic import op

revision: str = "9b028d806fea"
down_revision: str | None = "20260913_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint(
        "document_analyses_document_id_key",
        "document_analyses",
        type_="unique",
    )


def downgrade() -> None:
    op.create_unique_constraint(
        "document_analyses_document_id_key",
        "document_analyses",
        ["document_id"],
    )
