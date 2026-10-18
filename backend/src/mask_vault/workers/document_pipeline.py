"""Application-owned document processing entry point."""

from __future__ import annotations

from logging import getLogger
from typing import TYPE_CHECKING
from uuid import UUID

from mask_vault.core.config import get_settings
from mask_vault.infrastructure.database import SessionFactory
from mask_vault.models.job import ProcessingJob
from mask_vault.modules.document_intelligence.extraction.dependencies import (
    get_image_page_normalizer,
    get_pdf_coordinate_extractor,
)
from mask_vault.modules.document_intelligence.extraction.service import (
    DocumentPreprocessingService,
)
from mask_vault.modules.document_intelligence.layout.dependencies import (
    get_layout_entity_evidence_detector,
    get_layout_model_runtime,
    get_layout_relation_detector,
    get_layout_representation_builder,
    get_learned_layout_detector,
)
from mask_vault.modules.document_intelligence.layout.layoutlmv3 import (
    LayoutLMv3Runtime,
)
from mask_vault.modules.document_intelligence.layout.learned_detector import (
    LearnedLayoutEntityDetector,
)
from mask_vault.modules.document_intelligence.layout.page_images import (
    DocumentPageImageProvider,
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

if TYPE_CHECKING:
    from mask_vault.modules.document_intelligence.pii.custom_contextual_model import (
        CustomContextualPiiDetector,
    )
from mask_vault.modules.document_intelligence.pii.dependencies import (
    get_contextual_address_detector,
    get_contextual_ner_detector,
    get_custom_contextual_shadow_detector,
    get_presidio_detector,
    get_structured_pattern_detector,
)
from mask_vault.modules.document_intelligence.pii.presidio_detector import (
    PresidioStructuredDetector,
)
from mask_vault.modules.document_intelligence.pii.service import (
    StructuredPiiDetectionService,
)
from mask_vault.modules.document_intelligence.vision.photo_detector import (
    PhotographDetector,
)
from mask_vault.modules.document_intelligence.vision.qr_detector import (
    QrCodeDetector,
)
from mask_vault.modules.document_intelligence.vision.service import (
    VisualSensitiveContentDetectionService,
)
from mask_vault.modules.document_intelligence.vision.signature_detector import (
    SignatureDetector,
)
from mask_vault.modules.ingestion.dependencies import get_document_storage
from mask_vault.modules.ingestion.types import (
    ProcessingJobStatus,
    ProcessingStage,
)
from mask_vault.modules.policy.evaluator import PurposePolicyEvaluator
from mask_vault.modules.policy.service import PurposePolicyService
from mask_vault.modules.redaction.engine import PermanentRedactionEngine
from mask_vault.modules.redaction.service import PermanentRedactionService
from mask_vault.modules.verification.service import SanitizedDocumentVerificationService
from mask_vault.modules.verification.verifier import SanitizedDocumentVerifier

logger = getLogger(__name__)


async def process_document_job(
    job_id: UUID,
) -> None:
    """Run document extraction, detection, and purpose-aware policy evaluation."""

    async with SessionFactory() as session:
        job = await session.get(
            ProcessingJob,
            job_id,
        )

        if job is None:
            logger.warning(
                "document_processing_job_missing",
                extra={
                    "job_id": str(
                        job_id
                    ),
                },
            )
            return

        if (
            job.status
            in {
                ProcessingJobStatus.COMPLETED,
                ProcessingJobStatus.CANCELLED,
            }
            or job.stage
            == ProcessingStage.COMPLETE
        ):
            logger.info(
                "document_processing_terminal_noop",
                extra={
                    "job_id": str(
                        job_id
                    ),
                    "status": job.status.value,
                    "stage": job.stage.value,
                },
            )
            return

        if (
            job.stage
            == ProcessingStage.HUMAN_REVIEW
        ):
            logger.info(
                "document_processing_awaiting_review",
                extra={
                    "job_id": str(
                        job_id
                    ),
                },
            )
            return

        if (
            job.stage
            in {
                ProcessingStage.REDACTION,
                ProcessingStage.VERIFICATION,
            }
        ):
            storage = get_document_storage()

            try:
                if (
                    job.stage
                    == ProcessingStage.REDACTION
                ):
                    redaction = PermanentRedactionService(
                        session=session,
                        storage=storage,
                        engine=PermanentRedactionEngine(),
                    )

                    await redaction.process_job(
                        job_id
                    )

                verification = (
                    SanitizedDocumentVerificationService(
                        session=session,
                        storage=storage,
                        verifier=SanitizedDocumentVerifier(),
                    )
                )

                await verification.process_job(
                    job_id
                )

            except Exception:
                logger.exception(
                    "document_post_review_task_failed",
                    extra={
                        "job_id": str(
                            job_id
                        ),
                    },
                )

            return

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

            if settings.pii_detection_enabled:
                presidio_detector: PresidioStructuredDetector | None = None
                contextual_ner_detector: ContextualNerDetector | None = None
                contextual_ner_shadow_detector: CustomContextualPiiDetector | None = None
                contextual_address_detector: ContextualAddressDetector | None = None

                if settings.presidio_enabled:
                    presidio_detector = get_presidio_detector()

                if settings.contextual_ner_enabled:
                    contextual_ner_detector = get_contextual_ner_detector()

                if settings.contextual_ner_shadow_enabled:
                    if contextual_ner_detector is None:
                        logger.warning(
                            "custom_contextual_shadow_reference_unavailable",
                            extra={
                                "job_id": str(job_id),
                            },
                        )
                    else:
                        try:
                            contextual_ner_shadow_detector = (
                                get_custom_contextual_shadow_detector()
                            )
                        except Exception:
                            logger.warning(
                                "custom_contextual_shadow_initialization_failed",
                                extra={
                                    "job_id": str(job_id),
                                },
                            )

                contextual_ner_shadow_active = (
                    settings.contextual_ner_shadow_enabled
                    and contextual_ner_detector is not None
                    and contextual_ner_shadow_detector is not None
                )

                if settings.contextual_address_enabled:
                    contextual_address_detector = get_contextual_address_detector()

                layout_builder = None
                layout_relation_detector = None
                layout_entity_detector = None

                if (
                    settings.layout_relation_enabled
                    or settings.layout_model_enabled
                ):
                    layout_builder = get_layout_representation_builder()

                if settings.layout_relation_enabled:
                    layout_relation_detector = get_layout_relation_detector()
                    layout_entity_detector = (
                        get_layout_entity_evidence_detector()
                    )

                layout_model_runtime: LayoutLMv3Runtime | None = None
                learned_layout_detector: LearnedLayoutEntityDetector | None = None
                layout_page_image_provider: DocumentPageImageProvider | None = None

                if settings.layout_model_enabled:
                    layout_page_image_provider = DocumentPageImageProvider(
                        session=session,
                        storage=storage,
                        render_dpi=settings.page_render_dpi,
                    )

                    try:
                        layout_model_runtime = get_layout_model_runtime()
                        learned_layout_detector = get_learned_layout_detector()

                    except Exception:
                        logger.exception(
                            "layout_model_initialization_failed",
                            extra={
                                "job_id": str(job_id),
                            },
                        )

                detection = StructuredPiiDetectionService(
                    session=session,
                    storage=storage,
                    pattern_detector=get_structured_pattern_detector(),
                    presidio_detector=presidio_detector,
                    presidio_enabled=settings.presidio_enabled,
                    contextual_ner_detector=contextual_ner_detector,
                    contextual_ner_enabled=settings.contextual_ner_enabled,
                    contextual_ner_shadow_detector=contextual_ner_shadow_detector,
                    contextual_ner_shadow_enabled=(
                        contextual_ner_shadow_active
                    ),
                    contextual_address_detector=contextual_address_detector,
                    contextual_address_enabled=settings.contextual_address_enabled,
                    layout_builder=layout_builder,
                    layout_relation_detector=layout_relation_detector,
                    layout_entity_evidence_detector=layout_entity_detector,
                    layout_relation_enabled=settings.layout_relation_enabled,
                    layout_model_runtime=layout_model_runtime,
                    learned_layout_detector=learned_layout_detector,
                    layout_page_image_provider=layout_page_image_provider,
                    layout_model_enabled=settings.layout_model_enabled,
                )

                await detection.process_job(job_id)

            if settings.visual_detection_enabled:
                visual_page_image_provider = DocumentPageImageProvider(
                    session=session,
                    storage=storage,
                    render_dpi=settings.page_render_dpi,
                )

                visual_detection = VisualSensitiveContentDetectionService(
                    session=session,
                    storage=storage,
                    page_image_provider=visual_page_image_provider,
                    qr_detector=QrCodeDetector(),
                    photo_detector=PhotographDetector(),
                    signature_detector=SignatureDetector(),
                )

                await visual_detection.process_job(job_id)

            policy = PurposePolicyService(
                session=session,
                evaluator=PurposePolicyEvaluator(),
            )

            await policy.process_job(job_id)

        except Exception:
            logger.exception(
                "document_processing_task_failed",
                extra={
                    "job_id": str(job_id),
                },
            )