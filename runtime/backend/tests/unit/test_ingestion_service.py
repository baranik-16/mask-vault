"""End-to-end service test for validated encrypted ingestion and delete-now semantics."""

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
from mask_vault.modules.ingestion.service import DocumentIngestionService
from mask_vault.modules.ingestion.storage import LocalEncryptedStorage
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    DocumentType,
    ProcessingJobStatus,
    SharingPurpose,
)
from mask_vault.modules.ingestion.validator import DocumentUploadValidator


def _image_upload() -> UploadFile:
    output = BytesIO()
    Image.new("RGB", (80, 80), "white").save(output, format="PNG")
    return UploadFile(
        filename="synthetic.png",
        file=BytesIO(output.getvalue()),
        headers=Headers({"content-type": "image/png"}),
    )


@pytest.mark.asyncio
async def test_ingestion_creates_queued_job_and_delete_removes_ciphertext(tmp_path: Path) -> None:
    database_path = tmp_path / "test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{database_path.as_posix()}")
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    settings = Settings(environment="test", runtime_storage_path=tmp_path / "storage")
    storage = LocalEncryptedStorage(settings.runtime_storage_path, os.urandom(32))
    validator = DocumentUploadValidator(settings)

    async with session_factory() as session:
        service = DocumentIngestionService(
            session=session,
            storage=storage,
            validator=validator,
            settings=settings,
        )
        document, job = await service.ingest(
            upload=_image_upload(),
            document_type=DocumentType.BANK_STATEMENT,
            sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        )

        assert document.status == DocumentStatus.QUEUED
        assert job.status == ProcessingJobStatus.QUEUED
        assert document.storage_key is not None
        assert await storage.exists(document.storage_key)

        storage_key = document.storage_key
        deleted = await service.delete_document(document.id)
        assert deleted.status == DocumentStatus.DELETED
        assert deleted.storage_key is None
        assert deleted.deleted_at is not None
        assert not await storage.exists(storage_key)

        refreshed_job = await service.get_job(job.id)
        assert refreshed_job.status == ProcessingJobStatus.CANCELLED

    await engine.dispose()
