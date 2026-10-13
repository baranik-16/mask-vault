"""Schema contract tests for protected document artifact kinds."""

from mask_vault.models.artifact import ArtifactKind, DocumentArtifact


def test_document_artifact_kind_column_fits_all_enum_values() -> None:
    """Every supported artifact kind must fit the persisted column type."""

    kind_column_type = DocumentArtifact.__table__.c.kind.type

    maximum_value_length = max(
        len(artifact_kind.value)
        for artifact_kind in ArtifactKind
    )

    assert kind_column_type.length is not None
    assert kind_column_type.length >= maximum_value_length
