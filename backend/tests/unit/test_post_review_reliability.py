"""Reliability tests for post-review document processing."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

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
from mask_vault.modules.redaction.engine import (
    PermanentRedactionEngine,
)
from mask_vault.modules.redaction.service import (
    PermanentRedactionService,
)
from mask_vault.modules.redaction.types import (
    SanitizedDocument,
)
from mask_vault.workers import document_pipeline


async def _database(
    tmp_path: Path,
) -> tuple[
    object,
    async_sessionmaker[AsyncSession],
]:
    engine = create_async_engine(
        "sqlite+aiosqlite:///"
        f"{(tmp_path / 'reliability.db').as_posix()}"
    )

    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all
        )

    return engine, async_sessionmaker(
        engine,
        expire_on_commit=False,
    )


async def _document_and_job(
    *,
    session: AsyncSession,
    storage: LocalEncryptedStorage,
    document_status: DocumentStatus,
    job_status: ProcessingJobStatus,
    stage: ProcessingStage,
    progress_percent: int,
    failure_code: str | None = None,
) -> tuple[
    Document,
    ProcessingJob,
]:
    source = b"ORIGINAL PRIVATE DOCUMENT"

    source_key = await storage.put(
        source
    )

    document = Document(
        document_type=DocumentType.BANK_STATEMENT,
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        status=document_status,
        media_type="application/pdf",
        file_extension=".pdf",
        byte_size=len(
            source
        ),
        page_count=1,
        sha256_hex=sha256(
            source
        ).hexdigest(),
        storage_key=source_key,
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
        status=job_status,
        stage=stage,
        progress_percent=progress_percent,
        failure_code=failure_code,
    )

    session.add(
        job
    )

    await session.commit()

    return document, job


@pytest.mark.asyncio
async def test_redaction_reuses_existing_sanitized_artifact(
    tmp_path: Path,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    sanitized = b"EXISTING SANITIZED OUTPUT"

    async with session_factory() as session:
        document, job = await _document_and_job(
            session=session,
            storage=storage,
            document_status=DocumentStatus.FAILED,
            job_status=ProcessingJobStatus.FAILED,
            stage=ProcessingStage.REDACTION,
            progress_percent=90,
            failure_code="permanent_redaction_failed",
        )

        storage_key = await storage.put(
            sanitized
        )

        artifact = DocumentArtifact(
            document_id=document.id,
            kind=ArtifactKind.SANITIZED_DOCUMENT,
            storage_key=storage_key,
            media_type="application/pdf",
            byte_size=len(
                sanitized
            ),
            sha256_hex=sha256(
                sanitized
            ).hexdigest(),
            page_number=None,
        )

        session.add(
            artifact
        )

        await session.commit()

        artifact_id = artifact.id
        job_id = job.id
        document_id = document.id

        returned = await PermanentRedactionService(
            session=session,
            storage=storage,
            engine=PermanentRedactionEngine(),
        ).process_job(
            job_id
        )

        assert returned.id == artifact_id

        artifact_count = await session.scalar(
            select(
                func.count(
                    DocumentArtifact.id
                )
            ).where(
                DocumentArtifact.document_id
                == document_id,
                DocumentArtifact.kind
                == ArtifactKind.SANITIZED_DOCUMENT,
            )
        )

        assert artifact_count == 1

        await session.refresh(
            job
        )

        await session.refresh(
            document
        )

        assert (
            job.status
            == ProcessingJobStatus.QUEUED
        )

        assert (
            job.stage
            == ProcessingStage.VERIFICATION
        )

        assert job.progress_percent == 95
        assert job.failure_code is None

        assert (
            document.status
            == DocumentStatus.PROCESSING
        )

        assert (
            await storage.read(
                storage_key
            )
            == sanitized
        )

    await engine.dispose()


@pytest.mark.asyncio
async def test_worker_noops_for_completed_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    async with session_factory() as session:
        _, job = await _document_and_job(
            session=session,
            storage=storage,
            document_status=DocumentStatus.COMPLETED,
            job_status=ProcessingJobStatus.COMPLETED,
            stage=ProcessingStage.COMPLETE,
            progress_percent=100,
        )

        job_id = job.id

    class ForbiddenService:
        def __init__(
            self,
            *args: object,
            **kwargs: object,
        ) -> None:
            del args
            del kwargs

            raise AssertionError(
                "Completed job must be a no-op."
            )

    monkeypatch.setattr(
        document_pipeline,
        "SessionFactory",
        session_factory,
    )

    monkeypatch.setattr(
        document_pipeline,
        "DocumentPreprocessingService",
        ForbiddenService,
    )

    monkeypatch.setattr(
        document_pipeline,
        "PermanentRedactionService",
        ForbiddenService,
    )

    monkeypatch.setattr(
        document_pipeline,
        "SanitizedDocumentVerificationService",
        ForbiddenService,
    )

    await document_pipeline.process_document_job(
        job_id
    )

    await engine.dispose()


@pytest.mark.asyncio
async def test_failed_verification_job_is_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    async with session_factory() as session:
        _, job = await _document_and_job(
            session=session,
            storage=storage,
            document_status=DocumentStatus.FAILED,
            job_status=ProcessingJobStatus.FAILED,
            stage=ProcessingStage.VERIFICATION,
            progress_percent=95,
            failure_code=(
                "sanitized_document_verification_failed"
            ),
        )

        job_id = job.id

    verification_calls: list[object] = []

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

    class ForbiddenService:
        def __init__(
            self,
            *args: object,
            **kwargs: object,
        ) -> None:
            del args
            del kwargs

            raise AssertionError(
                "Retry must resume at verification."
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
        "PermanentRedactionService",
        ForbiddenService,
    )

    monkeypatch.setattr(
        document_pipeline,
        "DocumentPreprocessingService",
        ForbiddenService,
    )

    await document_pipeline.process_document_job(
        job_id
    )

    assert verification_calls == [
        job_id
    ]

    await engine.dispose()


@pytest.mark.asyncio
async def test_database_rejects_duplicate_sanitized_artifact(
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
        document, _ = await _document_and_job(
            session=session,
            storage=storage,
            document_status=DocumentStatus.PROCESSING,
            job_status=ProcessingJobStatus.QUEUED,
            stage=ProcessingStage.VERIFICATION,
            progress_percent=95,
        )

        document_id = document.id

        first_content = b"FIRST SANITIZED OUTPUT"
        second_content = b"SECOND SANITIZED OUTPUT"

        first_key = await storage.put(
            first_content
        )

        second_key = await storage.put(
            second_content
        )

        session.add(
            DocumentArtifact(
                document_id=document.id,
                kind=ArtifactKind.SANITIZED_DOCUMENT,
                storage_key=first_key,
                media_type="application/pdf",
                byte_size=len(
                    first_content
                ),
                sha256_hex=sha256(
                    first_content
                ).hexdigest(),
                page_number=None,
            )
        )

        await session.commit()

        session.add(
            DocumentArtifact(
                document_id=document.id,
                kind=ArtifactKind.SANITIZED_DOCUMENT,
                storage_key=second_key,
                media_type="application/pdf",
                byte_size=len(
                    second_content
                ),
                sha256_hex=sha256(
                    second_content
                ).hexdigest(),
                page_number=None,
            )
        )

        with pytest.raises(
            IntegrityError
        ):
            await session.commit()

        await session.rollback()

        count = await session.scalar(
            select(
                func.count(
                    DocumentArtifact.id
                )
            ).where(
                DocumentArtifact.document_id
                == document_id,
                DocumentArtifact.kind
                == ArtifactKind.SANITIZED_DOCUMENT,
            )
        )

        assert count == 1

    await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_redaction_loser_reuses_winner_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    class RecordingStorage(
        LocalEncryptedStorage
    ):
        def __init__(
            self,
            root: Path,
            key: bytes,
        ) -> None:
            super().__init__(
                root,
                key,
            )

            self.deleted_keys: list[str] = []

        async def delete(
            self,
            storage_key: str,
        ) -> None:
            self.deleted_keys.append(
                storage_key
            )

            await super().delete(
                storage_key
            )

    class FakeRedactionEngine:
        def redact(
            self,
            *,
            content: bytes,
            media_type: str,
            regions: object,
        ) -> SanitizedDocument:
            del content
            del regions

            return SanitizedDocument(
                content=b"LOSING WORKER SANITIZED OUTPUT",
                media_type=media_type,
                redaction_count=0,
            )

    storage = RecordingStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    winner_content = (
        b"WINNING WORKER SANITIZED OUTPUT"
    )

    winner_key = await storage.put(
        winner_content
    )

    async with session_factory() as session:
        document, job = await _document_and_job(
            session=session,
            storage=storage,
            document_status=DocumentStatus.PROCESSING,
            job_status=ProcessingJobStatus.QUEUED,
            stage=ProcessingStage.REDACTION,
            progress_percent=90,
        )

        document_id = document.id
        job_id = job.id

        service = PermanentRedactionService(
            session=session,
            storage=storage,
            engine=FakeRedactionEngine(),  # type: ignore[arg-type]
        )

        async def fake_review(
            received_document_id: object,
        ) -> object:
            assert received_document_id == document_id

            return SimpleNamespace(
                policy_evaluation_run_id=uuid4(),
                decisions=[],
            )

        async def fake_policy(
            policy_run_id: object,
        ) -> object:
            del policy_run_id

            return SimpleNamespace(
                decisions=[]
            )

        monkeypatch.setattr(
            service,
            "_load_latest_review",
            fake_review,
        )

        monkeypatch.setattr(
            service,
            "_load_policy_run",
            fake_policy,
        )

        original_commit = session.commit
        commit_count = 0

        async def racing_commit() -> None:
            nonlocal commit_count

            commit_count += 1

            if commit_count != 2:
                await original_commit()
                return

            # Discard this worker's pending DB artifact,
            # then simulate the other worker committing first.
            await session.rollback()

            async with session_factory() as winner_session:
                winner_job = await winner_session.get(
                    ProcessingJob,
                    job_id,
                )

                winner_document = await winner_session.get(
                    Document,
                    document_id,
                )

                assert winner_job is not None
                assert winner_document is not None

                winner_session.add(
                    DocumentArtifact(
                        document_id=document_id,
                        kind=ArtifactKind.SANITIZED_DOCUMENT,
                        storage_key=winner_key,
                        media_type="application/pdf",
                        byte_size=len(
                            winner_content
                        ),
                        sha256_hex=sha256(
                            winner_content
                        ).hexdigest(),
                        page_number=None,
                    )
                )

                winner_job.status = (
                    ProcessingJobStatus.QUEUED
                )

                winner_job.stage = (
                    ProcessingStage.VERIFICATION
                )

                winner_job.progress_percent = 95
                winner_job.failure_code = None

                winner_document.status = (
                    DocumentStatus.PROCESSING
                )

                await winner_session.commit()

            raise IntegrityError(
                "INSERT INTO document_artifacts",
                {},
                Exception(
                    "duplicate sanitized artifact"
                ),
            )

        monkeypatch.setattr(
            session,
            "commit",
            racing_commit,
        )

        returned = await service.process_job(
            job_id
        )

        assert (
            returned.storage_key
            == winner_key
        )

        assert len(
            storage.deleted_keys
        ) == 1

        loser_key = storage.deleted_keys[0]

        assert loser_key != winner_key

        assert not await storage.exists(
            loser_key
        )

        assert await storage.exists(
            winner_key
        )

    async with session_factory() as verify_session:
        artifact_count = await verify_session.scalar(
            select(
                func.count(
                    DocumentArtifact.id
                )
            ).where(
                DocumentArtifact.document_id
                == document_id,
                DocumentArtifact.kind
                == ArtifactKind.SANITIZED_DOCUMENT,
            )
        )

        recovered_job = await verify_session.get(
            ProcessingJob,
            job_id,
        )

        recovered_document = await verify_session.get(
            Document,
            document_id,
        )

        assert artifact_count == 1

        assert recovered_job is not None
        assert recovered_document is not None

        assert (
            recovered_job.status
            == ProcessingJobStatus.QUEUED
        )

        assert (
            recovered_job.stage
            == ProcessingStage.VERIFICATION
        )

        assert (
            recovered_document.status
            == DocumentStatus.PROCESSING
        )

    await engine.dispose()

