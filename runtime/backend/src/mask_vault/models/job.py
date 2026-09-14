"""Asynchronous processing job persistence model."""

from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import DateTime, ForeignKey, Integer, String
from sqlalchemy import Enum as SAEnum
from sqlalchemy.orm import Mapped, mapped_column, relationship

from mask_vault.models.base import Base, TimestampMixin
from mask_vault.modules.ingestion.types import ProcessingJobStatus, ProcessingStage

if TYPE_CHECKING:
    from mask_vault.models.document import Document


def _enum_values(enum_class: type[Enum]) -> list[str]:
    return [str(member.value) for member in enum_class]


class ProcessingJob(TimestampMixin, Base):
    """Lifecycle record for background document processing."""

    __tablename__ = "processing_jobs"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[ProcessingJobStatus] = mapped_column(
        SAEnum(
            ProcessingJobStatus,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            name="processing_job_status",
        ),
        default=ProcessingJobStatus.QUEUED,
        nullable=False,
        index=True,
    )
    stage: Mapped[ProcessingStage] = mapped_column(
        SAEnum(
            ProcessingStage,
            values_callable=_enum_values,
            native_enum=False,
            create_constraint=True,
            name="processing_stage",
        ),
        default=ProcessingStage.PREPROCESSING,
        nullable=False,
    )
    progress_percent: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failure_code: Mapped[str | None] = mapped_column(String(80), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    document: Mapped["Document"] = relationship(back_populates="jobs")
