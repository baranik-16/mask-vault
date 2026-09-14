"""Non-sensitive persistence models for PII detection runs and entities."""

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from mask_vault.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from mask_vault.models.document import Document


class EntityDetectionRun(TimestampMixin, Base):
    """One completed PII detection pass for a document."""

    __tablename__ = "entity_detection_runs"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    schema_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1.0")
    detector_version: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_count: Mapped[int] = mapped_column(Integer, nullable=False)
    processing_duration_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    document: Mapped["Document"] = relationship(back_populates="detection_runs")
    entities: Mapped[list["DetectedEntity"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class DetectedEntity(TimestampMixin, Base):
    """Safe spatial metadata for one detected entity.

    Plaintext entity values are intentionally omitted and remain only in the encrypted
    detection manifest.
    """

    __tablename__ = "detected_entities"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    run_id: Mapped[UUID] = mapped_column(
        ForeignKey("entity_detection_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x0: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y0: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y1: Mapped[float] = mapped_column(Float, nullable=False)
    detector_sources: Mapped[list[str]] = mapped_column(JSON, nullable=False)

    run: Mapped["EntityDetectionRun"] = relationship(back_populates="entities")
