"""Integration-focused tests for sanitized-output verification."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pymupdf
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
from mask_vault.models.detection import (
    DetectedEntity,
    EntityDetectionRun,
)
from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob
from mask_vault.models.policy import (
    PolicyDecisionRecord,
    PolicyEvaluationRun,
)
from mask_vault.models.review import (
    HumanReviewDecision,
    HumanReviewRun,
)
from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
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
from mask_vault.modules.policy.types import (
    PolicyAction,
    PolicySubjectKind,
)
from mask_vault.modules.redaction.engine import (
    PermanentRedactionEngine,
)
from mask_vault.modules.redaction.types import (
    RedactionRegion,
)
from mask_vault.modules.verification.service import (
    SanitizedDocumentVerificationService,
)
from mask_vault.modules.verification.verifier import (
    SanitizedDocumentVerifier,
)


def _source_pdf() -> tuple[
    bytes,
    NormalizedBoundingBox,
]:
    document = pymupdf.open()

    page = document.new_page(
        width=300,
        height=200,
    )

    page.insert_text(
        (30, 80),
        "SECRET VALUE",
    )

    page.insert_text(
        (30, 150),
        "VISIBLE VALUE",
    )

    rectangle = page.search_for(
        "SECRET VALUE"
    )[0]

    bbox = NormalizedBoundingBox(
        x0=rectangle.x0 / page.rect.width,
        y0=rectangle.y0 / page.rect.height,
        x1=rectangle.x1 / page.rect.width,
        y1=rectangle.y1 / page.rect.height,
    )

    content = document.tobytes()

    document.close()

    return content, bbox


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


async def _build_verified_fixture(
    *,
    session: AsyncSession,
    storage: LocalEncryptedStorage,
    source_bytes: bytes,
    bbox: NormalizedBoundingBox,
    sanitized_bytes: bytes,
) -> tuple[
    Document,
    ProcessingJob,
    DocumentArtifact,
]:
    now = datetime.now(
        UTC
    )

    source_storage_key = await storage.put(
        source_bytes
    )

    document = Document(
        document_type=DocumentType.BANK_STATEMENT,
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        status=DocumentStatus.PROCESSING,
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
            now
            + timedelta(
                days=1
            )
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
        failure_code=None,
    )

    session.add(
        job
    )

    entity_run = EntityDetectionRun(
        document_id=document.id,
        schema_version="1.0",
        detector_version="test-detector",
        entity_count=1,
        processing_duration_ms=1,
        completed_at=now,
    )

    session.add(
        entity_run
    )

    await session.flush()

    entity = DetectedEntity(
        run_id=entity_run.id,
        page_number=1,
        entity_type="person_name",
        confidence=0.99,
        bbox_x0=bbox.x0,
        bbox_y0=bbox.y0,
        bbox_x1=bbox.x1,
        bbox_y1=bbox.y1,
        detector_sources=[
            "test"
        ],
    )

    session.add(
        entity
    )

    await session.flush()

    policy_run = PolicyEvaluationRun(
        document_id=document.id,
        entity_detection_run_id=entity_run.id,
        visual_detection_run_id=None,
        schema_version="1.0",
        policy_version="test-policy",
        sharing_purpose=(
            SharingPurpose.PROOF_OF_ADDRESS.value
        ),
        decision_count=1,
        retain_count=0,
        redact_count=1,
        review_count=0,
        processing_duration_ms=1,
        completed_at=now,
    )

    session.add(
        policy_run
    )

    await session.flush()

    policy_decision = PolicyDecisionRecord(
        run_id=policy_run.id,
        subject_id=entity.id,
        subject_kind=(
            PolicySubjectKind.ENTITY.value
        ),
        subject_type="person_name",
        page_number=1,
        confidence=0.99,
        action=PolicyAction.REDACT.value,
        rule_id="test-redaction",
        rationale="Synthetic test decision.",
    )

    session.add(
        policy_decision
    )

    await session.flush()

    review_run = HumanReviewRun(
        document_id=document.id,
        policy_evaluation_run_id=policy_run.id,
        decision_count=1,
        override_count=0,
        completed_at=now,
    )

    session.add(
        review_run
    )

    await session.flush()

    session.add(
        HumanReviewDecision(
            review_run_id=review_run.id,
            policy_decision_id=policy_decision.id,
            proposed_action=PolicyAction.REDACT.value,
            final_action=PolicyAction.REDACT.value,
            was_overridden=False,
            note=None,
        )
    )

    sanitized_storage_key = await storage.put(
        sanitized_bytes
    )

    artifact = DocumentArtifact(
        document_id=document.id,
        kind=ArtifactKind.SANITIZED_DOCUMENT,
        storage_key=sanitized_storage_key,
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
        job,
        artifact,
    )


@pytest.mark.asyncio
async def test_verification_service_completes_verified_document(
    tmp_path: Path,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    source_bytes, bbox = _source_pdf()

    sanitized = PermanentRedactionEngine().redact(
        content=source_bytes,
        media_type="application/pdf",
        regions=[
            RedactionRegion(
                page_number=1,
                bbox=bbox,
            )
        ],
    )

    async with session_factory() as session:
        (
            document,
            job,
            _,
        ) = await _build_verified_fixture(
            session=session,
            storage=storage,
            source_bytes=source_bytes,
            bbox=bbox,
            sanitized_bytes=sanitized.content,
        )

        service = (
            SanitizedDocumentVerificationService(
                session=session,
                storage=storage,
                verifier=SanitizedDocumentVerifier(),
            )
        )

        result = await service.process_job(
            job.id
        )

        assert result.region_count == 1
        assert result.page_count == 1

        await session.refresh(
            job
        )

        await session.refresh(
            document
        )

        assert (
            job.status
            == ProcessingJobStatus.COMPLETED
        )

        assert (
            job.stage
            == ProcessingStage.COMPLETE
        )

        assert job.progress_percent == 100

        assert job.failure_code is None

        assert job.completed_at is not None

        assert (
            document.status
            == DocumentStatus.COMPLETED
        )

    await engine.dispose()


@pytest.mark.asyncio
async def test_verification_service_fails_closed_when_redaction_is_incomplete(
    tmp_path: Path,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    source_bytes, bbox = _source_pdf()

    async with session_factory() as session:
        (
            document,
            job,
            artifact,
        ) = await _build_verified_fixture(
            session=session,
            storage=storage,
            source_bytes=source_bytes,
            bbox=bbox,
            sanitized_bytes=source_bytes,
        )

        failure_artifact_storage_key = str(
            artifact.storage_key
        )

        service = (
            SanitizedDocumentVerificationService(
                session=session,
                storage=storage,
                verifier=SanitizedDocumentVerifier(),
            )
        )

        with pytest.raises(
            AppError
        ) as exc_info:
            await service.process_job(
                job.id
            )

        assert (
            exc_info.value.code
            == "sanitized_document_verification_failed"
        )

        await session.refresh(
            job
        )

        await session.refresh(
            document
        )

        assert (
            job.status
            == ProcessingJobStatus.FAILED
        )

        assert (
            job.stage
            == ProcessingStage.VERIFICATION
        )

        assert job.progress_percent == 95

        assert (
            job.failure_code
            == "sanitized_document_verification_failed"
        )

        assert job.completed_at is None

        assert (
            document.status
            == DocumentStatus.FAILED
        )

        assert await storage.exists(
                failure_artifact_storage_key
        )

    await engine.dispose()
