"""Service test for encrypted OCR enrichment using a fake local engine."""

import os
from io import BytesIO
from pathlib import Path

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
    ExtractedTextSpan,
    NormalizedBoundingBox,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.ocr.service import OcrEnrichmentService
from mask_vault.modules.ingestion.service import DocumentIngestionService
from mask_vault.modules.ingestion.storage import LocalEncryptedStorage
from mask_vault.modules.ingestion.types import (
    DocumentType,
    ProcessingJobStatus,
    ProcessingStage,
    SharingPurpose,
)
from mask_vault.modules.ingestion.validator import DocumentUploadValidator


class FakeOcrEngine:
    def recognize(self, image_bytes: bytes) -> list[ExtractedTextSpan]:
        assert image_bytes.startswith(b"\x89PNG")
        return [
            ExtractedTextSpan(
                text="Account Number 4587 2196 0341",
                bbox=NormalizedBoundingBox(x0=0.1, y0=0.2, x1=0.6, y1=0.25),
                confidence=0.98,
                source=TextSource.OCR,
                granularity=TextGranularity.LINE,
            )
        ]


def _image_upload() -> UploadFile:
    image = Image.new("RGB", (900, 600), "white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return UploadFile(
        filename="synthetic.png",
        file=buffer,
        headers=Headers({"content-type": "image/png"}),
    )


@pytest.mark.asyncio
async def test_ocr_enriches_protected_manifest(tmp_path: Path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}")
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    settings = Settings(environment="test", runtime_storage_path=tmp_path / "storage")
    storage = LocalEncryptedStorage(settings.runtime_storage_path, os.urandom(32))

    async with session_factory() as session:
        ingestion = DocumentIngestionService(
            session=session,
            storage=storage,
            validator=DocumentUploadValidator(settings),
            settings=settings,
        )
        _document, job = await ingestion.ingest(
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
        analysis = await preprocessing.process_job(job.id)
        assert analysis.rendered_page_count == 1

        ocr = OcrEnrichmentService(
            session=session,
            storage=storage,
            engine=FakeOcrEngine(),
        )
        manifest = await ocr.process_job(job.id)

        assert len(manifest.pages[0].text_spans) == 1
        assert manifest.pages[0].text_spans[0].source is TextSource.OCR
        assert "4587" in manifest.pages[0].text_spans[0].text

        refreshed_job = await ingestion.get_job(job.id)
        assert refreshed_job.status == ProcessingJobStatus.QUEUED
        assert refreshed_job.stage == ProcessingStage.DETECTION
        assert refreshed_job.progress_percent == 50

    await engine.dispose()
