"""Document-ingestion API contracts."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from mask_vault.modules.ingestion.types import DocumentStatus, DocumentType, SharingPurpose
from mask_vault.schemas.jobs import ProcessingJobResponse


class DocumentResponse(BaseModel):
    """Safe document metadata returned to clients."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_type: DocumentType
    sharing_purpose: SharingPurpose
    status: DocumentStatus
    media_type: str
    file_extension: str
    byte_size: int
    page_count: int
    created_at: datetime
    retention_expires_at: datetime


class DocumentCreateResponse(BaseModel):
    """Upload result containing safe document metadata and its queued processing job."""

    document: DocumentResponse
    job: ProcessingJobResponse


class DocumentDeleteResponse(BaseModel):
    """Confirmation that protected document bytes were deleted."""

    id: UUID
    status: DocumentStatus
    deleted_at: datetime
