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
from mask_vault.modules.document_intelligence.ocr.dependencies import (
    get_ocr_engine,
)
from mask_vault.modules.document_intelligence.ocr.engine import OcrEngine
from mask_vault.modules.document_intelligence.ocr.service import (
    OcrEnrichmentService,
)
from mask_vault.modules.document_intelligence.pii.contextual_address import (
    ContextualAddressDetector,
)
from mask_vault.modules.document_intelligence.pii.contextual_ner import (
    ContextualNerDetector,
)
from mask_vault.modules.document_intelligence.pii.dependencies import (
    get_contextual_address_detector,
    get_contextual_ner_detector,
    get_presidio_detector,
    get_structured_pattern_detector,
)
from mask_vault.modules.document_intelligence.pii.presidio_detector import (
    PresidioStructuredDetector,
)
from mask_vault.modules.document_intelligence.pii.service import (
    StructuredPiiDetectionService,
)
from mask_vault.modules.ingestion.dependencies import (
    get_document_storage,
)

logger = getLogger(__name__)


async def process_document_job(job_id: UUID) -> None:
    """Run extraction, OCR enrichment, and local entity detection.

    The callable remains execution-backend agnostic. FastAPI currently
    schedules it as an application background task; a durable worker can
    invoke the same orchestration later without moving document-intelligence
    logic into the HTTP layer.
    """

    async with SessionFactory() as session:
        settings = get_settings()
        storage = get_document_storage()

        preprocessing = DocumentPreprocessingService(
            session=session,
            storage=storage,
            pdf_extractor=get_pdf_coordinate_extractor(),
            image_normalizer=get_image_page_normalizer(),
        )

        try:
            analysis = await preprocessing.process_job(job_id)

            ocr_engine: OcrEngine | None = None

            if analysis.rendered_page_count > 0 and settings.ocr_enabled:
                ocr_engine = get_ocr_engine()

            ocr = OcrEnrichmentService(
                session=session,
                storage=storage,
                engine=ocr_engine,
                enabled=settings.ocr_enabled,
            )

            await ocr.process_job(job_id)

            if not settings.pii_detection_enabled:
                return

            presidio_detector: PresidioStructuredDetector | None = None

            contextual_ner_detector: ContextualNerDetector | None = None

            contextual_address_detector: ContextualAddressDetector | None = None

            if settings.presidio_enabled:
                presidio_detector = get_presidio_detector()

            if settings.contextual_ner_enabled:
                contextual_ner_detector = get_contextual_ner_detector()

            if settings.contextual_address_enabled:
                contextual_address_detector = get_contextual_address_detector()

            detection = StructuredPiiDetectionService(
                session=session,
                storage=storage,
                pattern_detector=(get_structured_pattern_detector()),
                presidio_detector=presidio_detector,
                presidio_enabled=(settings.presidio_enabled),
                contextual_ner_detector=(contextual_ner_detector),
                contextual_ner_enabled=(settings.contextual_ner_enabled),
                contextual_address_detector=(contextual_address_detector),
                contextual_address_enabled=(settings.contextual_address_enabled),
            )

            await detection.process_job(job_id)

        except Exception:
            logger.exception(
                "document_processing_task_failed",
                extra={
                    "job_id": str(job_id),
                },
            )
