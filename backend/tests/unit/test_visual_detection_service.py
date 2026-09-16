"""Service test for protected visual sensitive-content detection."""

import os
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi import UploadFile
from PIL import Image
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from starlette.datastructures import Headers

from mask_vault.core.config import Settings
from mask_vault.models import Base
from mask_vault.modules.document_intelligence.extraction.image_processor import (
    ImagePageNormalizer,
)
from mask_vault.modules.document_intelligence.extraction.pdf_extractor import (
    PdfCoordinateExtractor,
)
from mask_vault.modules.document_intelligence.extraction.service import (
    DocumentPreprocessingService,
)
from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.layout.page_images import (
    DocumentPageImageProvider,
)
from mask_vault.modules.document_intelligence.vision.service import (
    VisualSensitiveContentDetectionService,
)
from mask_vault.modules.document_intelligence.vision.types import (
    VisualDetectionCandidate,
    VisualDetectorSource,
    VisualRegionType,
)
from mask_vault.modules.ingestion.service import DocumentIngestionService
from mask_vault.modules.ingestion.storage import LocalEncryptedStorage
from mask_vault.modules.ingestion.types import (
    DocumentType,
    ProcessingJobStatus,
    ProcessingStage,
    SharingPurpose,
)
from mask_vault.modules.ingestion.validator import DocumentUploadValidator


class FakeQrDetector:
    """Return one deterministic QR-code region."""

    def detect(
        self,
        image: np.ndarray,
        *,
        page_number: int,
    ) -> list[VisualDetectionCandidate]:
        assert image.size > 0

        return [
            VisualDetectionCandidate(
                region_type=VisualRegionType.QR_CODE,
                page_number=page_number,
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.20,
                    x1=0.40,
                    y1=0.50,
                ),
                confidence=1.0,
                source=VisualDetectorSource.OPENCV_QR,
            )
        ]


class FakePhotoDetector:
    """Return no photograph regions for the synthetic blank image."""

    def detect(
        self,
        image: np.ndarray,
        *,
        page_number: int,
    ) -> list[VisualDetectionCandidate]:
        assert image.size > 0
        assert page_number >= 1

        return []


class FakeSignatureDetector:
    """Return no signature regions for the synthetic blank image."""

    def detect(
        self,
        image: np.ndarray,
        *,
        page_number: int,
    ) -> list[VisualDetectionCandidate]:
        assert image.size > 0
        assert page_number >= 1

        return []


def _image_upload() -> UploadFile:
    image = Image.new(
        "RGB",
        (900, 600),
        "white",
    )

    buffer = BytesIO()
    image.save(
        buffer,
        format="PNG",
    )
    buffer.seek(0)

    return UploadFile(
        filename="synthetic.png",
        file=buffer,
        headers=Headers(
            {
                "content-type": "image/png",
            }
        ),
    )


@pytest.mark.asyncio
async def test_visual_detection_persists_protected_regions(
    tmp_path: Path,
) -> None:
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}"
    )

    session_factory = async_sessionmaker(
        engine,
        expire_on_commit=False,
    )

    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all
        )

    settings = Settings(
        environment="test",
        runtime_storage_path=tmp_path / "storage",
    )

    storage = LocalEncryptedStorage(
        settings.runtime_storage_path,
        os.urandom(32),
    )

    async with session_factory() as session:
        ingestion = DocumentIngestionService(
            session=session,
            storage=storage,
            validator=DocumentUploadValidator(settings),
            settings=settings,
        )

        document, job = await ingestion.ingest(
            upload=_image_upload(),
            document_type=DocumentType.BANK_STATEMENT,
            sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        )

        preprocessing = DocumentPreprocessingService(
            session=session,
            storage=storage,
            pdf_extractor=PdfCoordinateExtractor(),
            image_normalizer=ImagePageNormalizer(),
        )

        analysis = await preprocessing.process_job(
            job.id
        )

        assert analysis.rendered_page_count == 1

        page_image_provider = DocumentPageImageProvider(
            session=session,
            storage=storage,
            render_dpi=settings.page_render_dpi,
        )

        detection = VisualSensitiveContentDetectionService(
            session=session,
            storage=storage,
            page_image_provider=page_image_provider,
            qr_detector=FakeQrDetector(),  # type: ignore[arg-type]
            photo_detector=FakePhotoDetector(),  # type: ignore[arg-type]
            signature_detector=FakeSignatureDetector(),  # type: ignore[arg-type]
        )

        run = await detection.process_job(
            job.id
        )

        assert run.document_id == document.id
        assert run.region_count == 1
        assert len(run.regions) == 1

        region = run.regions[0]

        assert region.page_number == 1
        assert region.region_type == VisualRegionType.QR_CODE.value
        assert region.detector_source == VisualDetectorSource.OPENCV_QR.value

        refreshed_job = await ingestion.get_job(
            job.id
        )

        assert refreshed_job.status == ProcessingJobStatus.QUEUED
        assert refreshed_job.stage == ProcessingStage.DETECTION
        assert refreshed_job.progress_percent == 75

    await engine.dispose()