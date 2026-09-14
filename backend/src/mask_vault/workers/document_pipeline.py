"""Application-owned document processing entry point."""

from __future__ import annotations

from logging import getLogger
from uuid import UUID

from mask_vault.core.config import get_settings
from mask_vault.infrastructure.database import SessionFactory
from mask_vault.modules.document_intelligence.extraction.dependencies import (
    get_image_page_normalizer,
    get_pdf_coordinate_extractor,
)
from mask_vault.modules.document_intelligence.extraction.service import (
    DocumentPreprocessingService,
)
from mask_vault.modules.document_intelligence.ocr.dependencies import get_ocr_engine
from mask_vault.modules.document_intelligence.ocr.engine import OcrEngine
from mask_vault.modules.document_intelligence.ocr.service import OcrEnrichmentService
from mask_vault.modules.ingestion.dependencies import get_document_storage

logger = getLogger(__name__)


async def process_document_job(job_id: UUID) -> None:
    """Run extraction and OCR using a fresh database session.

    The callable remains execution-backend agnostic. FastAPI currently schedules it
    as an application background task; a durable Celery worker can invoke the same
    orchestration later without moving intelligence logic into the HTTP layer.
    """

    async with SessionFactory() as session:
        preprocessing = DocumentPreprocessingService(
            session=session,
            storage=get_document_storage(),
            pdf_extractor=get_pdf_coordinate_extractor(),
            image_normalizer=get_image_page_normalizer(),
        )
        try:
            analysis = await preprocessing.process_job(job_id)
            engine: OcrEngine | None = None
            if analysis.rendered_page_count > 0 and get_settings().ocr_enabled:
                engine = get_ocr_engine()

            ocr = OcrEnrichmentService(
                session=session,
                storage=get_document_storage(),
                engine=engine,
                enabled=get_settings().ocr_enabled,
            )
            await ocr.process_job(job_id)
        except Exception:
            logger.exception("document_processing_task_failed", extra={"job_id": str(job_id)})
