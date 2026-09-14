"""Service-level tests for protected coordinate extraction and artifact lifecycle."""

import os
from io import BytesIO
from pathlib import Path

import pymupdf
import pytest
from fastapi import UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from starlette.datastructures import Headers

from mask_vault.core.config import Settings
from mask_vault.models import Base, DocumentArtifact
from mask_vault.modules.document_intelligence.extraction.image_processor import (
    ImagePageNormalizer,
)
from mask_vault.modules.document_intelligence.extraction.pdf_extractor import (
    PdfCoordinateExtractor,
)
from mask_vault.modules.document_intelligence.extraction.service import (
    DocumentPreprocessingService,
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


def _pdf_upload() -> UploadFile:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_text((72, 96), "Example Person", fontsize=12)
    page.insert_text((72, 124), "Reference 1234567890", fontsize=12)
    content = document.tobytes()
    document.close()
    return UploadFile(
        filename="synthetic.pdf",
        file=BytesIO(content),
        headers=Headers({"content-type": "application/pdf"}),
    )


@pytest.mark.asyncio
async def test_preprocessing_persists_encrypted_manifest_and_summary(tmp_path: Path) -> None:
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
        document, job = await ingestion.ingest(
            upload=_pdf_upload(),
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
        manifest = await preprocessing.read_manifest(document.id)

        assert analysis.page_count == 1
        assert analysis.native_text_pages == 1
        assert analysis.image_only_pages == 0
        assert analysis.extracted_word_count >= 4
        assert len(manifest.pages) == 1
        assert any(word.text == "1234567890" for word in manifest.pages[0].text_spans)

        refreshed_job = await ingestion.get_job(job.id)
        assert refreshed_job.status == ProcessingJobStatus.QUEUED
        assert refreshed_job.stage == ProcessingStage.DETECTION
        assert refreshed_job.progress_percent == 35

        artifact_rows = (
            (
                await session.execute(
                    select(DocumentArtifact).where(DocumentArtifact.document_id == document.id)
                )
            )
            .scalars()
            .all()
        )
        assert len(artifact_rows) == 1
        assert await storage.exists(artifact_rows[0].storage_key)

        artifact_storage_key = artifact_rows[0].storage_key
        await ingestion.delete_document(document.id)
        assert not await storage.exists(artifact_storage_key)
        remaining_artifacts = (
            (
                await session.execute(
                    select(DocumentArtifact).where(DocumentArtifact.document_id == document.id)
                )
            )
            .scalars()
            .all()
        )
        assert remaining_artifacts == []

    await engine.dispose()
