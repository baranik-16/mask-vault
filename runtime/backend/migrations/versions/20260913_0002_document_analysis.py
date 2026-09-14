"""Add protected extraction artifacts and analysis summaries.

Revision ID: 20260913_0002
Revises: 20260908_0001
Create Date: 2026-09-13
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20260913_0002"
down_revision: str | None = "20260908_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    artifact_kind = sa.Enum(
        "extraction_manifest",
        "page_render",
        name="document_artifact_kind",
        native_enum=False,
        create_constraint=True,
    )

    op.create_table(
        "document_artifacts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("kind", artifact_kind, nullable=False),
        sa.Column("storage_key", sa.String(length=160), nullable=False),
        sa.Column("media_type", sa.String(length=96), nullable=False),
        sa.Column("byte_size", sa.BigInteger(), nullable=False),
        sa.Column("sha256_hex", sa.String(length=64), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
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
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("storage_key"),
    )
    op.create_index(
        "ix_document_artifacts_document_id",
        "document_artifacts",
        ["document_id"],
        unique=False,
    )
    op.create_index(
        "ix_document_artifacts_kind",
        "document_artifacts",
        ["kind"],
        unique=False,
    )

    op.create_table(
        "document_analyses",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("schema_version", sa.String(length=16), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=False),
        sa.Column("native_text_pages", sa.Integer(), nullable=False),
        sa.Column("image_only_pages", sa.Integer(), nullable=False),
        sa.Column("mixed_content_pages", sa.Integer(), nullable=False),
        sa.Column("extracted_word_count", sa.Integer(), nullable=False),
        sa.Column("rendered_page_count", sa.Integer(), nullable=False),
        sa.Column("processing_duration_ms", sa.Integer(), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=False),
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
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("document_id"),
    )
    op.create_index(
        "ix_document_analyses_document_id",
        "document_analyses",
        ["document_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ix_document_analyses_document_id", table_name="document_analyses")
    op.drop_table("document_analyses")
    op.drop_index("ix_document_artifacts_kind", table_name="document_artifacts")
    op.drop_index("ix_document_artifacts_document_id", table_name="document_artifacts")
    op.drop_table("document_artifacts")
