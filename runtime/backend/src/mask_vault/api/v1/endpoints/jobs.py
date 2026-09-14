"""Processing-job status endpoints."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.config import get_settings
from mask_vault.infrastructure.database import get_database_session
from mask_vault.modules.ingestion.dependencies import get_document_storage, get_upload_validator
from mask_vault.modules.ingestion.service import DocumentIngestionService
from mask_vault.modules.ingestion.storage import DocumentStorage
from mask_vault.modules.ingestion.validator import DocumentUploadValidator
from mask_vault.schemas.jobs import ProcessingJobResponse

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}", response_model=ProcessingJobResponse)
async def get_processing_job(
    job_id: UUID,
    session: Annotated[AsyncSession, Depends(get_database_session)],
    storage: Annotated[DocumentStorage, Depends(get_document_storage)],
    validator: Annotated[DocumentUploadValidator, Depends(get_upload_validator)],
) -> ProcessingJobResponse:
    """Return current non-sensitive processing lifecycle state."""

    service = DocumentIngestionService(
        session=session,
        storage=storage,
        validator=validator,
        settings=get_settings(),
    )
    job = await service.get_job(job_id)
    return ProcessingJobResponse.model_validate(job)
