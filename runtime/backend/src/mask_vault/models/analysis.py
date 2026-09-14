"""Document extraction summary persistence model."""

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import DateTime, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from mask_vault.models.base import Base, TimestampMixin

if TYPE_CHECKING:
    from mask_vault.models.document import Document


class DocumentAnalysis(TimestampMixin, Base):
    """Non-sensitive summary of coordinate-aware document extraction.

    Raw extracted text and page-level coordinates are intentionally kept out of the
    relational database and stored only inside an encrypted extraction manifest.
    """

    __tablename__ = "document_analyses"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    schema_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1.0")
    page_count: Mapped[int] = mapped_column(Integer, nullable=False)
    native_text_pages: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    image_only_pages: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mixed_content_pages: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    extracted_word_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rendered_page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processing_duration_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    document: Mapped["Document"] = relationship(back_populates="analysis")
