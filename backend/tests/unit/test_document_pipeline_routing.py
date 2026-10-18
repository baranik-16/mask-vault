"""Routing tests for the document processing worker."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import (
    async_sessionmaker,
    create_async_engine,
)

from mask_vault.models import Base
from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    DocumentType,
    ProcessingJobStatus,
    ProcessingStage,
    SharingPurpose,
)
from mask_vault.workers import document_pipeline


@pytest.mark.asyncio
async def test_redaction_stage_routes_directly_to_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_async_engine(
        "sqlite+aiosqlite:///"
        f"{(tmp_path / 'test.db').as_posix()}"
    )

    session_factory = async_sessionmaker(
        engine,
        expire_on_commit=False,
    )

    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all
        )

    async with session_factory() as session:
        document = Document(
            document_type=(
                DocumentType.BANK_STATEMENT
            ),
            sharing_purpose=(
                SharingPurpose.PROOF_OF_ADDRESS
            ),
            status=DocumentStatus.PROCESSING,
            media_type="application/pdf",
            file_extension=".pdf",
            byte_size=128,
            page_count=1,
            sha256_hex="0" * 64,
            storage_key="objects/test.mvault",
            retention_expires_at=(
                datetime.now(UTC)
                + timedelta(days=1)
            ),
        )

        session.add(
            document
        )

        await session.flush()

        job = ProcessingJob(
            document_id=document.id,
            status=ProcessingJobStatus.QUEUED,
            stage=ProcessingStage.REDACTION,
            progress_percent=90,
        )

        session.add(
            job
        )

        await session.commit()

        job_id = job.id

    redaction_calls = []

    class FakeRedactionService:
        def __init__(
            self,
            *,
            session: object,
            storage: object,
            engine: object,
        ) -> None:
            del session
            del storage
            del engine

        async def process_job(
            self,
            received_job_id: object,
        ) -> None:
            redaction_calls.append(
                received_job_id
            )

    class ForbiddenPreprocessingService:
        def __init__(
            self,
            *args: object,
            **kwargs: object,
        ) -> None:
            del args
            del kwargs

            raise AssertionError(
                "Preprocessing must not be "
                "constructed for a REDACTION job."
            )

    monkeypatch.setattr(
        document_pipeline,
        "SessionFactory",
        session_factory,
    )

    monkeypatch.setattr(
        document_pipeline,
        "get_document_storage",
        lambda: object(),
    )

    monkeypatch.setattr(
        document_pipeline,
        "get_settings",
        lambda: object(),
    )

    monkeypatch.setattr(
        document_pipeline,
        "PermanentRedactionService",
        FakeRedactionService,
    )

    monkeypatch.setattr(
        document_pipeline,
        "DocumentPreprocessingService",
        ForbiddenPreprocessingService,
    )

    await document_pipeline.process_document_job(
        job_id
    )

    assert redaction_calls == [
        job_id
    ]

    await engine.dispose()


@pytest.mark.asyncio
async def test_verification_stage_routes_directly_to_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_async_engine(
        "sqlite+aiosqlite:///"
        f"{(tmp_path / 'verification.db').as_posix()}"
    )

    session_factory = async_sessionmaker(
        engine,
        expire_on_commit=False,
    )

    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all
        )

    async with session_factory() as session:
        document = Document(
            document_type=(
                DocumentType.BANK_STATEMENT
            ),
            sharing_purpose=(
                SharingPurpose.PROOF_OF_ADDRESS
            ),
            status=DocumentStatus.PROCESSING,
            media_type="application/pdf",
            file_extension=".pdf",
            byte_size=128,
            page_count=1,
            sha256_hex="0" * 64,
            storage_key="objects/test.mvault",
            retention_expires_at=(
                datetime.now(UTC)
                + timedelta(days=1)
            ),
        )

        session.add(
            document
        )

        await session.flush()

        job = ProcessingJob(
            document_id=document.id,
            status=ProcessingJobStatus.QUEUED,
            stage=ProcessingStage.VERIFICATION,
            progress_percent=95,
        )

        session.add(
            job
        )

        await session.commit()

        job_id = job.id

    verification_calls = []

    class FakeVerificationService:
        def __init__(
            self,
            *,
            session: object,
            storage: object,
            verifier: object,
        ) -> None:
            del session
            del storage
            del verifier

        async def process_job(
            self,
            received_job_id: object,
        ) -> None:
            verification_calls.append(
                received_job_id
            )

    class ForbiddenRedactionService:
        def __init__(
            self,
            *args: object,
            **kwargs: object,
        ) -> None:
            del args
            del kwargs

            raise AssertionError(
                "Redaction must not restart "
                "for a VERIFICATION job."
            )

    class ForbiddenPreprocessingService:
        def __init__(
            self,
            *args: object,
            **kwargs: object,
        ) -> None:
            del args
            del kwargs

            raise AssertionError(
                "Preprocessing must not restart "
                "for a VERIFICATION job."
            )

    monkeypatch.setattr(
        document_pipeline,
        "SessionFactory",
        session_factory,
    )

    monkeypatch.setattr(
        document_pipeline,
        "get_document_storage",
        lambda: object(),
    )

    monkeypatch.setattr(
        document_pipeline,
        "get_settings",
        lambda: object(),
    )

    monkeypatch.setattr(
        document_pipeline,
        "PermanentRedactionService",
        ForbiddenRedactionService,
    )

    monkeypatch.setattr(
        document_pipeline,
        "SanitizedDocumentVerificationService",
        FakeVerificationService,
    )

    monkeypatch.setattr(
        document_pipeline,
        "SanitizedDocumentVerifier",
        lambda: object(),
    )

    monkeypatch.setattr(
        document_pipeline,
        "DocumentPreprocessingService",
        ForbiddenPreprocessingService,
    )

    await document_pipeline.process_document_job(
        job_id
    )

    assert verification_calls == [
        job_id
    ]

    await engine.dispose()
