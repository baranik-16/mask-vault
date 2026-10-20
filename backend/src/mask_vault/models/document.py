
"""Document persistence model."""

from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import BigInteger, DateTime, ForeignKey, Integer, String
from sqlalchemy import Enum as SAEnum
from sqlalchemy.orm import Mapped, mapped_column, relationship

from mask_vault.models.base import Base, TimestampMixin
from mask_vault.models.detection import EntityDetectionRun
from mask_vault.models.user import LEGACY_ADMIN_ID
from mask_vault.modules.ingestion.types import DocumentStatus, DocumentType, SharingPurpose

if TYPE_CHECKING:
    from mask_vault.models.analysis import DocumentAnalysis
    from mask_vault.models.artifact import DocumentArtifact
    from mask_vault.models.job import ProcessingJob


def _enum_values(enum_class: type[Enum]) -> list[str]:
    return [str(member.value) for member in enum_class]


class Document(TimestampMixin, Base):
    """Metadata for an encrypted uploaded document.

    Raw document bytes and extracted PII are intentionally not stored in this table.
    """

    __tablename__ = "documents"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    owner_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
        default=lambda: LEGACY_ADMIN_ID,
        index=True,
    )
    document_type: Mapped[DocumentType] = mapped_column(
        SAEnum(
            DocumentType,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            name="document_type",
        ),
        nullable=False,
    )
    sharing_purpose: Mapped[SharingPurpose] = mapped_column(
        SAEnum(
            SharingPurpose,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            name="sharing_purpose",
        ),
        nullable=False,
    )
    status: Mapped[DocumentStatus] = mapped_column(
        SAEnum(
            DocumentStatus,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            name="document_status",
        ),
        default=DocumentStatus.QUEUED,
        nullable=False,
        index=True,
    )

    media_type: Mapped[str] = mapped_column(String(64), nullable=False)
    file_extension: Mapped[str] = mapped_column(String(8), nullable=False)
    byte_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hex: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    storage_key: Mapped[str | None] = mapped_column(String(160), nullable=True, unique=True)
    retention_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    jobs: Mapped[list["ProcessingJob"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )
    artifacts: Mapped[list["DocumentArtifact"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )
    analysis: Mapped["DocumentAnalysis | None"] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        uselist=False,
    )
    detection_runs: Mapped[list["EntityDetectionRun"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )
