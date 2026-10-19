"""Expand supported document types and sharing purposes.

Revision ID: 20261019_0009
Revises: 20261018_0008
Create Date: 2026-10-19
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261019_0009"
down_revision: str | None = "20261018_0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


DOCUMENT_TYPES = (
    "bank_statement",
    "payslip",
    "academic_certificate",
    "aadhaar_card",
    "pan_card",
    "driving_licence",
    "passport",
    "utility_bill",
)

SHARING_PURPOSES = (
    "proof_of_address",
    "proof_of_income",
    "academic_verification",
    "identity_verification",
    "kyc_verification",
    "age_verification",
    "employment_verification",
    "loan_application",
)

OLD_DOCUMENT_TYPES = (
    "bank_statement",
    "payslip",
    "academic_certificate",
)

OLD_SHARING_PURPOSES = (
    "proof_of_address",
    "proof_of_income",
    "academic_verification",
)


def _quoted(values: tuple[str, ...]) -> str:
    return ", ".join(
        f"'{value}'"
        for value in values
    )


def upgrade() -> None:
    """Expand persisted document taxonomy."""

    op.drop_constraint(
        "document_type",
        "documents",
        type_="check",
    )

    op.drop_constraint(
        "sharing_purpose",
        "documents",
        type_="check",
    )

    op.alter_column(
        "documents",
        "sharing_purpose",
        existing_type=sa.String(length=21),
        type_=sa.String(length=23),
        existing_nullable=False,
    )

    op.create_check_constraint(
        "document_type",
        "documents",
        (
            "document_type IN ("
            + _quoted(DOCUMENT_TYPES)
            + ")"
        ),
    )

    op.create_check_constraint(
        "sharing_purpose",
        "documents",
        (
            "sharing_purpose IN ("
            + _quoted(SHARING_PURPOSES)
            + ")"
        ),
    )


def downgrade() -> None:
    """Restore original taxonomy only when safe."""

    bind = op.get_bind()

    new_document_rows = bind.execute(
        sa.text(
            "SELECT COUNT(*) "
            "FROM documents "
            "WHERE document_type NOT IN ("
            + _quoted(OLD_DOCUMENT_TYPES)
            + ")"
        )
    ).scalar_one()

    new_purpose_rows = bind.execute(
        sa.text(
            "SELECT COUNT(*) "
            "FROM documents "
            "WHERE sharing_purpose NOT IN ("
            + _quoted(OLD_SHARING_PURPOSES)
            + ")"
        )
    ).scalar_one()

    if new_document_rows:
        raise RuntimeError(
            "Cannot downgrade while documents use newly added document types."
        )

    if new_purpose_rows:
        raise RuntimeError(
            "Cannot downgrade while documents use newly added sharing purposes."
        )

    op.drop_constraint(
        "document_type",
        "documents",
        type_="check",
    )

    op.drop_constraint(
        "sharing_purpose",
        "documents",
        type_="check",
    )

    op.alter_column(
        "documents",
        "sharing_purpose",
        existing_type=sa.String(length=23),
        type_=sa.String(length=21),
        existing_nullable=False,
    )

    op.create_check_constraint(
        "document_type",
        "documents",
        (
            "document_type IN ("
            + _quoted(OLD_DOCUMENT_TYPES)
            + ")"
        ),
    )

    op.create_check_constraint(
        "sharing_purpose",
        "documents",
        (
            "sharing_purpose IN ("
            + _quoted(OLD_SHARING_PURPOSES)
            + ")"
        ),
    )
