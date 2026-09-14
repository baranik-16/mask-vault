"""Safe extraction-summary API contracts."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class DocumentAnalysisResponse(BaseModel):
    """Non-sensitive extraction summary suitable for operational inspection."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    schema_version: str
    page_count: int
    native_text_pages: int
    image_only_pages: int
    mixed_content_pages: int
    extracted_word_count: int
    rendered_page_count: int
    processing_duration_ms: int
    completed_at: datetime
