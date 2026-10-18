"""Protected document artifact persistence model."""

from enum import Enum, StrEnum
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import BigInteger, ForeignKey, Index, Integer, String, text
from sqlalchemy import Enum as SAEnum
from sqlalchemy.orm import Mapped, mapped_column, relationship

from mask_vault.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from mask_vault.models.document import Document


class ArtifactKind(StrEnum):
    """Server-side artifact roles produced by document processing."""

    EXTRACTION_MANIFEST = "extraction_manifest"
    PAGE_RENDER = "page_render"
    DETECTION_MANIFEST = "detection_manifest"
    VISUAL_DETECTION_MANIFEST = "visual_detection_manifest"
    SANITIZED_DOCUMENT = "sanitized_document"


def _enum_values(enum_class: type[Enum]) -> list[str]:
    return [str(member.value) for member in enum_class]


class DocumentArtifact(TimestampMixin, Base):
    """Encrypted processing artifact associated with a document.

    Artifact payloads remain in protected object storage. The database records only
    non-sensitive metadata required for lifecycle management and later pipeline stages.
    """

    __tablename__ = "document_artifacts"

    __table_args__ = (
        Index(
            "uq_document_artifacts_one_sanitized_per_document",
            "document_id",
            unique=True,
            postgresql_where=text(
                "kind = 'sanitized_document'"
            ),
            sqlite_where=text(
                "kind = 'sanitized_document'"
            ),
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    kind: Mapped[ArtifactKind] = mapped_column(
        SAEnum(
            ArtifactKind,
            values_callable=_enum_values,
            native_enum=False,
            length=64,
            create_constraint=True,
            name="document_artifact_kind",
        ),
        nullable=False,
        index=True,
    )
    storage_key: Mapped[str] = mapped_column(String(160), nullable=False, unique=True)
    media_type: Mapped[str] = mapped_column(String(96), nullable=False)
    byte_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256_hex: Mapped[str] = mapped_column(String(64), nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)

    document: Mapped["Document"] = relationship(back_populates="artifacts")
