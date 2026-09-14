"""Processing-job API contracts."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from mask_vault.modules.ingestion.types import ProcessingJobStatus, ProcessingStage


class ProcessingJobResponse(BaseModel):
    """Non-sensitive processing lifecycle information safe for the web UI."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    status: ProcessingJobStatus
    stage: ProcessingStage
    progress_percent: int
    failure_code: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
