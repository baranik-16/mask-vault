"""Add sanitized document artifact kind.

Revision ID: 20261018_0007
Revises: 20261013_0006
"""

from alembic import op

revision = "20261018_0007"
down_revision = "20261013_0006"
branch_labels = None
depends_on = None

_ARTIFACT_KINDS = (
    "extraction_manifest",
    "page_render",
    "detection_manifest",
    "visual_detection_manifest",
    "sanitized_document",
)


def upgrade() -> None:
    """Allow protected sanitized document artifacts."""

    op.drop_constraint(
        "document_artifact_kind",
        "document_artifacts",
        type_="check",
    )

    artifact_values = ", ".join(
        f"'{value}'"
        for value in _ARTIFACT_KINDS
    )

    op.create_check_constraint(
        "document_artifact_kind",
        "document_artifacts",
        f"kind IN ({artifact_values})",
    )


def downgrade() -> None:
    """Remove sanitized artifacts and restore prior artifact kinds."""

    op.execute(
        "DELETE FROM document_artifacts "
        "WHERE kind = 'sanitized_document'"
    )

    op.drop_constraint(
        "document_artifact_kind",
        "document_artifacts",
        type_="check",
    )

    previous_values = ", ".join(
        f"'{value}'"
        for value in _ARTIFACT_KINDS
        if value != "sanitized_document"
    )

    op.create_check_constraint(
        "document_artifact_kind",
        "document_artifacts",
        f"kind IN ({previous_values})",
    )
