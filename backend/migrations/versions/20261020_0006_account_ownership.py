"""Register local user accounts and enforce document ownership.

Revision ID: 20261020_0006
Revises: 20261019_0009
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261020_0006"
down_revision: Union[str, None] = "20261019_0009"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("username", sa.String(length=32), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_users_username", "users", ["username"], unique=True)
    # Reserved record representing the original, environment-configured account.
    op.execute(
        "INSERT INTO users (id, username, password_hash, is_active) "
        "VALUES ('00000000-0000-4000-8000-000000000001', '__legacy_admin__', '!disabled!', FALSE)"
    )
    op.add_column("documents", sa.Column("owner_id", sa.Uuid(), nullable=True))
    # Existing encrypted records remain accessible exclusively to the original admin account.
    op.execute(
        "UPDATE documents SET owner_id = '00000000-0000-4000-8000-000000000001' "
        "WHERE owner_id IS NULL"
    )
    op.alter_column("documents", "owner_id", existing_type=sa.Uuid(), nullable=False)
    op.create_foreign_key(
        "fk_documents_owner_id_users", "documents", "users", ["owner_id"], ["id"],
        ondelete="RESTRICT",
    )
    op.create_index("ix_documents_owner_id", "documents", ["owner_id"])


def downgrade() -> None:
    op.drop_index("ix_documents_owner_id", table_name="documents")
    op.drop_constraint("fk_documents_owner_id_users", "documents", type_="foreignkey")
    op.drop_column("documents", "owner_id")
    op.drop_index("ix_users_username", table_name="users")
    op.drop_table("users")
