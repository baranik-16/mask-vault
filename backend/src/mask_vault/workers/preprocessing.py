"""Application-owned background entry point for document preprocessing."""

from __future__ import annotations

from logging import getLogger
from uuid import UUID

from mask_vault.infrastructure.database import SessionFactory
from mask_vault.modules.document_intelligence.extraction.dependencies import (
    get_image_page_normalizer,
    get_pdf_coordinate_extractor,
)
from mask_vault.modules.document_intelligence.extraction.service import DocumentPreprocessingService
from mask_vault.modules.ingestion.dependencies import get_document_storage

logger = getLogger(__name__)


async def preprocess_document_job(job_id: UUID) -> None:
    """Process a queued document using a fresh database session.

    The callable is execution-backend agnostic. The web application currently schedules it
    as a local background task; a durable worker adapter can invoke the same service later
    without moving extraction logic into the HTTP layer.
    """

    async with SessionFactory() as session:
        service = DocumentPreprocessingService(
            session=session,
            storage=get_document_storage(),
            pdf_extractor=get_pdf_coordinate_extractor(),
            image_normalizer=get_image_page_normalizer(),
        )
        try:
            await service.process_job(job_id)
        except Exception:
            logger.exception("document_preprocessing_task_failed", extra={"job_id": str(job_id)})
