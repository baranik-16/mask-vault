"""Create secure-ingestion document and processing-job tables.

Revision ID: 20260908_0001
Revises:
Create Date: 2026-09-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20260908_0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    document_type = sa.Enum(
        "bank_statement",
        "payslip",
        "academic_certificate",
        name="document_type",
        native_enum=False,
        create_constraint=True,
    )
    sharing_purpose = sa.Enum(
        "proof_of_address",
        "proof_of_income",
        "academic_verification",
        name="sharing_purpose",
        native_enum=False,
        create_constraint=True,
    )
    document_status = sa.Enum(
        "queued",
        "processing",
        "awaiting_review",
        "completed",
        "failed",
        "deleted",
        name="document_status",
        native_enum=False,
        create_constraint=True,
    )
    job_status = sa.Enum(
        "queued",
        "running",
        "awaiting_review",
        "completed",
        "failed",
        "cancelled",
        name="processing_job_status",
        native_enum=False,
        create_constraint=True,
    )
    processing_stage = sa.Enum(
        "preprocessing",
        "extraction",
        "detection",
        "policy_evaluation",
        "human_review",
        "redaction",
        "verification",
        "complete",
        name="processing_stage",
        native_enum=False,
        create_constraint=True,
    )

    op.create_table(
        "documents",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_type", document_type, nullable=False),
        sa.Column("sharing_purpose", sharing_purpose, nullable=False),
        sa.Column("status", document_status, nullable=False),
        sa.Column("media_type", sa.String(length=64), nullable=False),
        sa.Column("file_extension", sa.String(length=8), nullable=False),
        sa.Column("byte_size", sa.BigInteger(), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=False),
        sa.Column("sha256_hex", sa.String(length=64), nullable=False),
        sa.Column("storage_key", sa.String(length=160), nullable=True),
        sa.Column("retention_expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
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
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("storage_key"),
    )
    op.create_index("ix_documents_status", "documents", ["status"], unique=False)
    op.create_index("ix_documents_sha256_hex", "documents", ["sha256_hex"], unique=False)

    op.create_table(
        "processing_jobs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("status", job_status, nullable=False),
        sa.Column("stage", processing_stage, nullable=False),
        sa.Column("progress_percent", sa.Integer(), nullable=False),
        sa.Column("failure_code", sa.String(length=80), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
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
    )
    op.create_index(
        "ix_processing_jobs_document_id",
        "processing_jobs",
        ["document_id"],
        unique=False,
    )
    op.create_index("ix_processing_jobs_status", "processing_jobs", ["status"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_processing_jobs_status", table_name="processing_jobs")
    op.drop_index("ix_processing_jobs_document_id", table_name="processing_jobs")
    op.drop_table("processing_jobs")
    op.drop_index("ix_documents_sha256_hex", table_name="documents")
    op.drop_index("ix_documents_status", table_name="documents")
    op.drop_table("documents")
