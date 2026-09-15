"""Secure document-ingestion endpoints."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.config import get_settings
from mask_vault.infrastructure.database import get_database_session
from mask_vault.modules.document_intelligence.extraction.dependencies import (
    get_image_page_normalizer,
    get_pdf_coordinate_extractor,
)
from mask_vault.modules.document_intelligence.extraction.image_processor import (
    ImagePageNormalizer,
)
from mask_vault.modules.document_intelligence.extraction.pdf_extractor import (
    PdfCoordinateExtractor,
)
from mask_vault.modules.document_intelligence.extraction.service import (
    DocumentPreprocessingService,
)
from mask_vault.modules.document_intelligence.layout.page_images import (
    DocumentPageImageProvider,
)
from mask_vault.modules.document_intelligence.pii.dependencies import (
    get_presidio_detector,
    get_structured_pattern_detector,
)
from mask_vault.modules.document_intelligence.pii.presidio_detector import (
    PresidioStructuredDetector,
)
from mask_vault.modules.document_intelligence.pii.service import (
    StructuredPiiDetectionService,
)
from mask_vault.modules.document_intelligence.pii.structured import (
    StructuredPatternDetector,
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
from mask_vault.modules.ingestion.dependencies import (
    get_document_storage,
    get_upload_validator,
)
from mask_vault.modules.ingestion.service import DocumentIngestionService
from mask_vault.modules.ingestion.storage import DocumentStorage
from mask_vault.modules.ingestion.types import DocumentType, SharingPurpose
from mask_vault.modules.ingestion.validator import DocumentUploadValidator
from mask_vault.modules.policy.evaluator import PurposePolicyEvaluator
from mask_vault.modules.policy.service import PurposePolicyService
from mask_vault.schemas.analysis import DocumentAnalysisResponse
from mask_vault.schemas.detections import (
    DetectionRunResponse,
    VisualDetectionRunResponse,
)
from mask_vault.schemas.documents import (
    DocumentCreateResponse,
    DocumentDeleteResponse,
    DocumentResponse,
)
from mask_vault.schemas.jobs import ProcessingJobResponse
from mask_vault.schemas.policy import PolicyEvaluationRunResponse
from mask_vault.workers.document_pipeline import process_document_job

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: Annotated[UploadFile, File(description="PDF, JPEG, or PNG document")],
    document_type: Annotated[DocumentType, Form()],
    sharing_purpose: Annotated[SharingPurpose, Form()],
    background_tasks: BackgroundTasks,
    session: Annotated[AsyncSession, Depends(get_database_session)],
    storage: Annotated[DocumentStorage, Depends(get_document_storage)],
    validator: Annotated[
        DocumentUploadValidator,
        Depends(get_upload_validator),
    ],
) -> DocumentCreateResponse:
    """Validate, encrypt, register, and queue a document for later processing."""

    service = DocumentIngestionService(
        session=session,
        storage=storage,
        validator=validator,
        settings=get_settings(),
    )

    document, job = await service.ingest(
        upload=file,
        document_type=document_type,
        sharing_purpose=sharing_purpose,
    )

    background_tasks.add_task(
        process_document_job,
        job.id,
    )

    return DocumentCreateResponse(
        document=DocumentResponse.model_validate(document),
        job=ProcessingJobResponse.model_validate(job),
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
)
async def get_document(
    document_id: UUID,
    session: Annotated[AsyncSession, Depends(get_database_session)],
    storage: Annotated[DocumentStorage, Depends(get_document_storage)],
    validator: Annotated[
        DocumentUploadValidator,
        Depends(get_upload_validator),
    ],
) -> DocumentResponse:
    """Return safe metadata for an active document."""

    service = DocumentIngestionService(
        session=session,
        storage=storage,
        validator=validator,
        settings=get_settings(),
    )

    document = await service.get_document(
        document_id
    )

    return DocumentResponse.model_validate(
        document
    )


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
)
async def delete_document(
    document_id: UUID,
    session: Annotated[AsyncSession, Depends(get_database_session)],
    storage: Annotated[DocumentStorage, Depends(get_document_storage)],
    validator: Annotated[
        DocumentUploadValidator,
        Depends(get_upload_validator),
    ],
) -> DocumentDeleteResponse:
    """Delete protected bytes immediately and cancel an unfinished processing job."""

    service = DocumentIngestionService(
        session=session,
        storage=storage,
        validator=validator,
        settings=get_settings(),
    )

    document = await service.delete_document(
        document_id
    )

    assert document.deleted_at is not None

    return DocumentDeleteResponse(
        id=document.id,
        status=document.status,
        deleted_at=document.deleted_at,
    )


@router.get(
    "/{document_id}/analysis",
    response_model=DocumentAnalysisResponse,
)
async def get_document_analysis(
    document_id: UUID,
    session: Annotated[AsyncSession, Depends(get_database_session)],
    storage: Annotated[DocumentStorage, Depends(get_document_storage)],
    pdf_extractor: Annotated[
        PdfCoordinateExtractor,
        Depends(get_pdf_coordinate_extractor),
    ],
    image_normalizer: Annotated[
        ImagePageNormalizer,
        Depends(get_image_page_normalizer),
    ],
) -> DocumentAnalysisResponse:
    """Return non-sensitive extraction diagnostics for an already processed document."""

    service = DocumentPreprocessingService(
        session=session,
        storage=storage,
        pdf_extractor=pdf_extractor,
        image_normalizer=image_normalizer,
    )

    analysis = await service.get_analysis(
        document_id
    )

    return DocumentAnalysisResponse.model_validate(
        analysis
    )


@router.get(
    "/{document_id}/detections",
    response_model=DetectionRunResponse,
)
async def get_document_detections(
    document_id: UUID,
    session: Annotated[AsyncSession, Depends(get_database_session)],
    storage: Annotated[DocumentStorage, Depends(get_document_storage)],
    pattern_detector: Annotated[
        StructuredPatternDetector,
        Depends(get_structured_pattern_detector),
    ],
) -> DetectionRunResponse:
    """Return the latest non-sensitive entity metadata for a processed document."""

    settings = get_settings()

    presidio_detector: PresidioStructuredDetector | None = None

    if settings.presidio_enabled:
        presidio_detector = get_presidio_detector()

    service = StructuredPiiDetectionService(
        session=session,
        storage=storage,
        pattern_detector=pattern_detector,
        presidio_detector=presidio_detector,
        presidio_enabled=settings.presidio_enabled,
    )

    run = await service.get_latest_run(
        document_id
    )

    return DetectionRunResponse.model_validate(
        run
    )


@router.get(
    "/{document_id}/visual-detections",
    response_model=VisualDetectionRunResponse,
)
async def get_document_visual_detections(
    document_id: UUID,
    session: Annotated[AsyncSession, Depends(get_database_session)],
    storage: Annotated[DocumentStorage, Depends(get_document_storage)],
) -> VisualDetectionRunResponse:
    """Return the latest safe visual detection metadata for a document."""

    settings = get_settings()

    page_image_provider = DocumentPageImageProvider(
        session=session,
        storage=storage,
        render_dpi=settings.page_render_dpi,
    )

    service = VisualSensitiveContentDetectionService(
        session=session,
        storage=storage,
        page_image_provider=page_image_provider,
        qr_detector=QrCodeDetector(),
        photo_detector=PhotographDetector(),
        signature_detector=SignatureDetector(),
    )

    run = await service.get_latest_run(
        document_id
    )

    return VisualDetectionRunResponse.model_validate(
        run
    )


@router.get(
    "/{document_id}/policy",
    response_model=PolicyEvaluationRunResponse,
)
async def get_document_policy(
    document_id: UUID,
    session: Annotated[AsyncSession, Depends(get_database_session)],
) -> PolicyEvaluationRunResponse:
    """Return the latest purpose-aware privacy evaluation for a document."""

    service = PurposePolicyService(
        session=session,
        evaluator=PurposePolicyEvaluator(),
    )

    run = await service.get_latest_run(
        document_id
    )

    return PolicyEvaluationRunResponse.model_validate(
        run
    )