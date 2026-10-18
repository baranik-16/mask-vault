"""Tests for controlled sanitized-output release."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from mask_vault.core.exceptions import AppError
from mask_vault.models import Base
from mask_vault.models.artifact import (
    ArtifactKind,
    DocumentArtifact,
)
from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob
from mask_vault.modules.ingestion.storage import (
    LocalEncryptedStorage,
)
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    DocumentType,
    ProcessingJobStatus,
    ProcessingStage,
    SharingPurpose,
)
from mask_vault.modules.output.service import (
    SanitizedOutputService,
)


async def _database(
    tmp_path: Path,
) -> tuple[
    object,
    async_sessionmaker[AsyncSession],
]:
    engine = create_async_engine(
        "sqlite+aiosqlite:///"
        f"{(tmp_path / 'test.db').as_posix()}"
    )

    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all
        )

    return engine, async_sessionmaker(
        engine,
        expire_on_commit=False,
    )


async def _create_document(
    *,
    session: AsyncSession,
    storage: LocalEncryptedStorage,
    status: DocumentStatus,
    job_status: ProcessingJobStatus,
    job_stage: ProcessingStage,
    sanitized_bytes: bytes,
) -> tuple[
    Document,
    DocumentArtifact,
]:
    source_bytes = (
        b"ORIGINAL PRIVATE DOCUMENT"
    )

    source_storage_key = await storage.put(
        source_bytes
    )

    document = Document(
        document_type=DocumentType.BANK_STATEMENT,
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        status=status,
        media_type="application/pdf",
        file_extension=".pdf",
        byte_size=len(
            source_bytes
        ),
        page_count=1,
        sha256_hex=sha256(
            source_bytes
        ).hexdigest(),
        storage_key=source_storage_key,
        retention_expires_at=(
            datetime.now(UTC)
            + timedelta(days=1)
        ),
    )

    session.add(
        document
    )

    await session.flush()

    session.add(
        ProcessingJob(
            document_id=document.id,
            status=job_status,
            stage=job_stage,
            progress_percent=(
                100
                if job_status
                == ProcessingJobStatus.COMPLETED
                else 95
            ),
            completed_at=(
                datetime.now(UTC)
                if job_status
                == ProcessingJobStatus.COMPLETED
                else None
            ),
        )
    )

    storage_key = await storage.put(
        sanitized_bytes
    )

    artifact = DocumentArtifact(
        document_id=document.id,
        kind=ArtifactKind.SANITIZED_DOCUMENT,
        storage_key=storage_key,
        media_type="application/pdf",
        byte_size=len(
            sanitized_bytes
        ),
        sha256_hex=sha256(
            sanitized_bytes
        ).hexdigest(),
        page_number=None,
    )

    session.add(
        artifact
    )

    await session.commit()

    return (
        document,
        artifact,
    )


@pytest.mark.asyncio
async def test_output_service_releases_only_sanitized_bytes(
    tmp_path: Path,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    sanitized_bytes = (
        b"VERIFIED SANITIZED DOCUMENT"
    )

    async with session_factory() as session:
        document, _ = await _create_document(
            session=session,
            storage=storage,
            status=DocumentStatus.COMPLETED,
            job_status=ProcessingJobStatus.COMPLETED,
            job_stage=ProcessingStage.COMPLETE,
            sanitized_bytes=sanitized_bytes,
        )

        output = await SanitizedOutputService(
            session=session,
            storage=storage,
        ).load(
            document.id
        )

        assert (
            output.content
            == sanitized_bytes
        )

        assert (
            output.content
            != b"ORIGINAL PRIVATE DOCUMENT"
        )

        assert (
            output.media_type
            == "application/pdf"
        )

        assert output.filename.endswith(
            ".pdf"
        )

        assert (
            output.sha256_hex
            == sha256(
                sanitized_bytes
            ).hexdigest()
        )

    await engine.dispose()


@pytest.mark.asyncio
async def test_output_service_refuses_unverified_document(
    tmp_path: Path,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    async with session_factory() as session:
        document, _ = await _create_document(
            session=session,
            storage=storage,
            status=DocumentStatus.PROCESSING,
            job_status=ProcessingJobStatus.QUEUED,
            job_stage=ProcessingStage.VERIFICATION,
            sanitized_bytes=b"NOT YET VERIFIED",
        )

        with pytest.raises(
            AppError
        ) as exc_info:
            await SanitizedOutputService(
                session=session,
                storage=storage,
            ).load(
                document.id
            )

        assert (
            exc_info.value.code
            == "sanitized_output_not_ready"
        )

    await engine.dispose()


@pytest.mark.asyncio
async def test_output_service_refuses_integrity_mismatch(
    tmp_path: Path,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    async with session_factory() as session:
        document, artifact = await _create_document(
            session=session,
            storage=storage,
            status=DocumentStatus.COMPLETED,
            job_status=ProcessingJobStatus.COMPLETED,
            job_stage=ProcessingStage.COMPLETE,
            sanitized_bytes=b"VERIFIED OUTPUT",
        )

        artifact.sha256_hex = (
            "0" * 64
        )

        await session.commit()

        with pytest.raises(
            AppError
        ) as exc_info:
            await SanitizedOutputService(
                session=session,
                storage=storage,
            ).load(
                document.id
            )

        assert (
            exc_info.value.code
            == "sanitized_output_integrity_failed"
        )

    await engine.dispose()
