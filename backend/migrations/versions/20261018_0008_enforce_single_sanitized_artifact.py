"""Enforce one sanitized document artifact per document.

Revision ID: 20261018_0008
Revises: 20261018_0007
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20261018_0008"
down_revision = "20261018_0007"
branch_labels = None
depends_on = None

_INDEX_NAME = (
    "uq_document_artifacts_one_sanitized_per_document"
)


def upgrade() -> None:
    """Prevent concurrent workers from persisting duplicate sanitized output."""

    bind = op.get_bind()

    duplicate_document_id = bind.execute(
        sa.text(
            "SELECT document_id "
            "FROM document_artifacts "
            "WHERE kind = 'sanitized_document' "
            "GROUP BY document_id "
            "HAVING COUNT(*) > 1 "
            "LIMIT 1"
        )
    ).scalar_one_or_none()

    if duplicate_document_id is not None:
        raise RuntimeError(
            "Cannot enforce sanitized-artifact uniqueness "
            "while duplicate sanitized documents exist."
        )

    op.create_index(
        _INDEX_NAME,
        "document_artifacts",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text(
            "kind = 'sanitized_document'"
        ),
        sqlite_where=sa.text(
            "kind = 'sanitized_document'"
        ),
    )


def downgrade() -> None:
    """Remove the sanitized-artifact uniqueness guard."""

    op.drop_index(
        _INDEX_NAME,
        table_name="document_artifacts",
    )
