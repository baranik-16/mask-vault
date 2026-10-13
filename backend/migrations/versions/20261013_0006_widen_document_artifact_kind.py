"""Widen document artifact kind storage.

Revision ID: 20261013_0006
Revises: fab8fb6a43d8
"""

import sqlalchemy as sa
from alembic import op

revision = "20261013_0006"
down_revision = "fab8fb6a43d8"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Allow current and future protected artifact kind values."""

    op.alter_column(
        "document_artifacts",
        "kind",
        existing_type=sa.String(length=19),
        type_=sa.String(length=64),
        existing_nullable=False,
    )


def downgrade() -> None:
    """Restore the previous artifact-kind storage width safely."""

    bind = op.get_bind()

    oversized_count = bind.execute(
        sa.text(
            "SELECT COUNT(*) "
            "FROM document_artifacts "
            "WHERE char_length(kind) > 19"
        )
    ).scalar_one()

    if oversized_count:
        raise RuntimeError(
            "Cannot narrow document_artifacts.kind to VARCHAR(19) "
            "while longer artifact kinds are stored."
        )

    op.alter_column(
        "document_artifacts",
        "kind",
        existing_type=sa.String(length=64),
        type_=sa.String(length=19),
        existing_nullable=False,
    )
