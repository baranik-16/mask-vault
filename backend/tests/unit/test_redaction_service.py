"""Integration-focused tests for permanent redaction orchestration."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import pymupdf
import pytest
from sqlalchemy import select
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
from mask_vault.models.vision import (
    DetectedVisualRegion,
    VisualDetectionRun,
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
from mask_vault.modules.redaction.service import (
    PermanentRedactionService,
)


def _normalized_box(
    page: pymupdf.Page,
    rectangle: pymupdf.Rect,
) -> NormalizedBoundingBox:
    return NormalizedBoundingBox(
        x0=rectangle.x0 / page.rect.width,
        y0=rectangle.y0 / page.rect.height,
        x1=rectangle.x1 / page.rect.width,
        y1=rectangle.y1 / page.rect.height,
    )


def _source_pdf() -> tuple[
    bytes,
    dict[str, NormalizedBoundingBox],
]:
    document = pymupdf.open()

    page = document.new_page(
        width=400,
        height=300,
    )

    page.insert_text(
        (40, 60),
        "ENTITY SECRET",
    )

    page.insert_text(
        (40, 140),
        "VISUAL SECRET",
    )

    page.insert_text(
        (40, 220),
        "VISIBLE PUBLIC",
    )

    boxes = {
        label: _normalized_box(
            page,
            page.search_for(label)[0],
        )
        for label in (
            "ENTITY SECRET",
            "VISUAL SECRET",
            "VISIBLE PUBLIC",
        )
    }

    content = document.tobytes()
    document.close()

    return content, boxes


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


async def _base_document(
    *,
    session: AsyncSession,
    storage: LocalEncryptedStorage,
    source_bytes: bytes,
) -> tuple[
    Document,
    ProcessingJob,
]:
    storage_key = await storage.put(
        source_bytes
    )

    document = Document(
        document_type=DocumentType.BANK_STATEMENT,
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        status=DocumentStatus.PROCESSING,
        media_type="application/pdf",
        file_extension=".pdf",
        byte_size=len(source_bytes),
        page_count=1,
        sha256_hex=sha256(
            source_bytes
        ).hexdigest(),
        storage_key=storage_key,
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
        failure_code=None,
    )

    session.add(
        job
    )

    await session.commit()

    return document, job


async def _reviewed_document(
    *,
    session: AsyncSession,
    document: Document,
    boxes: dict[
        str,
        NormalizedBoundingBox,
    ],
) -> None:
    now = datetime.now(UTC)

    entity_run = EntityDetectionRun(
        document_id=document.id,
        schema_version="1.0",
        detector_version="test-entity-detector",
        entity_count=2,
        processing_duration_ms=1,
        completed_at=now,
    )

    visual_run = VisualDetectionRun(
        document_id=document.id,
        schema_version="1.0",
        detector_version="test-visual-detector",
        region_count=1,
        processing_duration_ms=1,
        completed_at=now,
    )

    session.add_all(
        [
            entity_run,
            visual_run,
        ]
    )

    await session.flush()

    entity_secret = DetectedEntity(
        run_id=entity_run.id,
        page_number=1,
        entity_type="person_name",
        confidence=0.99,
        bbox_x0=boxes[
            "ENTITY SECRET"
        ].x0,
        bbox_y0=boxes[
            "ENTITY SECRET"
        ].y0,
        bbox_x1=boxes[
            "ENTITY SECRET"
        ].x1,
        bbox_y1=boxes[
            "ENTITY SECRET"
        ].y1,
        detector_sources=[
            "test"
        ],
    )

    visible_entity = DetectedEntity(
        run_id=entity_run.id,
        page_number=1,
        entity_type="organization",
        confidence=0.99,
        bbox_x0=boxes[
            "VISIBLE PUBLIC"
        ].x0,
        bbox_y0=boxes[
            "VISIBLE PUBLIC"
        ].y0,
        bbox_x1=boxes[
            "VISIBLE PUBLIC"
        ].x1,
        bbox_y1=boxes[
            "VISIBLE PUBLIC"
        ].y1,
        detector_sources=[
            "test"
        ],
    )

    visual_secret = DetectedVisualRegion(
        run_id=visual_run.id,
        page_number=1,
        region_type="signature",
        confidence=0.98,
        bbox_x0=boxes[
            "VISUAL SECRET"
        ].x0,
        bbox_y0=boxes[
            "VISUAL SECRET"
        ].y0,
        bbox_x1=boxes[
            "VISUAL SECRET"
        ].x1,
        bbox_y1=boxes[
            "VISUAL SECRET"
        ].y1,
        detector_source="test",
    )

    session.add_all(
        [
            entity_secret,
            visible_entity,
            visual_secret,
        ]
    )

    await session.flush()

    policy_run = PolicyEvaluationRun(
        document_id=document.id,
        entity_detection_run_id=(
            entity_run.id
        ),
        visual_detection_run_id=(
            visual_run.id
        ),
        schema_version="1.0",
        policy_version="test-policy",
        sharing_purpose=(
            SharingPurpose.PROOF_OF_ADDRESS.value
        ),
        decision_count=3,
        retain_count=1,
        redact_count=1,
        review_count=1,
        processing_duration_ms=1,
        completed_at=now,
    )

    session.add(
        policy_run
    )

    await session.flush()

    entity_decision = PolicyDecisionRecord(
        run_id=policy_run.id,
        subject_id=entity_secret.id,
        subject_kind=(
            PolicySubjectKind.ENTITY.value
        ),
        subject_type="person_name",
        page_number=1,
        confidence=0.99,
        action=PolicyAction.REDACT.value,
        rule_id="test-redact-entity",
        rationale="Synthetic test decision.",
    )

    visual_decision = PolicyDecisionRecord(
        run_id=policy_run.id,
        subject_id=visual_secret.id,
        subject_kind=(
            PolicySubjectKind.VISUAL_REGION.value
        ),
        subject_type="signature",
        page_number=1,
        confidence=0.98,
        action=PolicyAction.REVIEW.value,
        rule_id="test-review-visual",
        rationale="Synthetic test decision.",
    )

    retain_decision = PolicyDecisionRecord(
        run_id=policy_run.id,
        subject_id=visible_entity.id,
        subject_kind=(
            PolicySubjectKind.ENTITY.value
        ),
        subject_type="organization",
        page_number=1,
        confidence=0.99,
        action=PolicyAction.RETAIN.value,
        rule_id="test-retain-entity",
        rationale="Synthetic test decision.",
    )

    session.add_all(
        [
            entity_decision,
            visual_decision,
            retain_decision,
        ]
    )

    await session.flush()

    review_run = HumanReviewRun(
        document_id=document.id,
        policy_evaluation_run_id=(
            policy_run.id
        ),
        decision_count=3,
        override_count=1,
        completed_at=now,
    )

    session.add(
        review_run
    )

    await session.flush()

    session.add_all(
        [
            HumanReviewDecision(
                review_run_id=review_run.id,
                policy_decision_id=(
                    entity_decision.id
                ),
                proposed_action=(
                    PolicyAction.REDACT.value
                ),
                final_action=(
                    PolicyAction.REDACT.value
                ),
                was_overridden=False,
                note=None,
            ),
            HumanReviewDecision(
                review_run_id=review_run.id,
                policy_decision_id=(
                    visual_decision.id
                ),
                proposed_action=(
                    PolicyAction.REVIEW.value
                ),
                final_action=(
                    PolicyAction.REDACT.value
                ),
                was_overridden=True,
                note="Synthetic approval.",
            ),
            HumanReviewDecision(
                review_run_id=review_run.id,
                policy_decision_id=(
                    retain_decision.id
                ),
                proposed_action=(
                    PolicyAction.RETAIN.value
                ),
                final_action=(
                    PolicyAction.RETAIN.value
                ),
                was_overridden=False,
                note=None,
            ),
        ]
    )

    await session.commit()


@pytest.mark.asyncio
async def test_redaction_service_creates_protected_sanitized_artifact(
    tmp_path: Path,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    source_bytes, boxes = _source_pdf()

    async with session_factory() as session:
        document, job = await _base_document(
            session=session,
            storage=storage,
            source_bytes=source_bytes,
        )

        await _reviewed_document(
            session=session,
            document=document,
            boxes=boxes,
        )

        service = PermanentRedactionService(
            session=session,
            storage=storage,
            engine=PermanentRedactionEngine(),
        )

        artifact = await service.process_job(
            job.id
        )

        assert (
            artifact.kind
            == ArtifactKind.SANITIZED_DOCUMENT
        )

        assert (
            artifact.media_type
            == "application/pdf"
        )

        sanitized_bytes = await storage.read(
            artifact.storage_key
        )

        assert (
            artifact.byte_size
            == len(sanitized_bytes)
        )

        assert (
            artifact.sha256_hex
            == sha256(
                sanitized_bytes
            ).hexdigest()
        )

        sanitized_pdf = pymupdf.open(
            stream=sanitized_bytes,
            filetype="pdf",
        )

        try:
            text = sanitized_pdf[0].get_text()
        finally:
            sanitized_pdf.close()

        assert "ENTITY SECRET" not in text
        assert "VISUAL SECRET" not in text
        assert "VISIBLE PUBLIC" in text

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

        assert (
            document.status
            == DocumentStatus.PROCESSING
        )

        result = await session.execute(
            select(
                DocumentArtifact
            ).where(
                DocumentArtifact.document_id
                == document.id,
                DocumentArtifact.kind
                == ArtifactKind.SANITIZED_DOCUMENT,
            )
        )

        artifacts = list(
            result.scalars().all()
        )

        assert len(artifacts) == 1

    await engine.dispose()


@pytest.mark.asyncio
async def test_redaction_service_requires_completed_review(
    tmp_path: Path,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    source_bytes, _ = _source_pdf()

    async with session_factory() as session:
        document, job = await _base_document(
            session=session,
            storage=storage,
            source_bytes=source_bytes,
        )

        service = PermanentRedactionService(
            session=session,
            storage=storage,
            engine=PermanentRedactionEngine(),
        )

        with pytest.raises(
            AppError
        ) as exc_info:
            await service.process_job(
                job.id
            )

        assert (
            exc_info.value.code
            == "human_review_required"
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
            document.status
            == DocumentStatus.FAILED
        )

        result = await session.execute(
            select(
                DocumentArtifact
            ).where(
                DocumentArtifact.document_id
                == document.id,
                DocumentArtifact.kind
                == ArtifactKind.SANITIZED_DOCUMENT,
            )
        )

        assert (
            result.scalar_one_or_none()
            is None
        )

    await engine.dispose()


@pytest.mark.asyncio
async def test_redaction_service_rejects_unresolvable_subject(
    tmp_path: Path,
) -> None:
    engine, session_factory = await _database(
        tmp_path
    )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    source_bytes, _ = _source_pdf()

    async with session_factory() as session:
        document, job = await _base_document(
            session=session,
            storage=storage,
            source_bytes=source_bytes,
        )

        now = datetime.now(UTC)

        entity_run = EntityDetectionRun(
            document_id=document.id,
            schema_version="1.0",
            detector_version="test-detector",
            entity_count=0,
            processing_duration_ms=1,
            completed_at=now,
        )

        session.add(
            entity_run
        )

        await session.flush()

        policy_run = PolicyEvaluationRun(
            document_id=document.id,
            entity_detection_run_id=(
                entity_run.id
            ),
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

        decision = PolicyDecisionRecord(
            run_id=policy_run.id,
            subject_id=uuid4(),
            subject_kind=(
                PolicySubjectKind.ENTITY.value
            ),
            subject_type="person_name",
            page_number=1,
            confidence=0.99,
            action=PolicyAction.REDACT.value,
            rule_id="missing-subject",
            rationale="Synthetic test decision.",
        )

        session.add(
            decision
        )

        await session.flush()

        review_run = HumanReviewRun(
            document_id=document.id,
            policy_evaluation_run_id=(
                policy_run.id
            ),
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
                policy_decision_id=decision.id,
                proposed_action=(
                    PolicyAction.REDACT.value
                ),
                final_action=(
                    PolicyAction.REDACT.value
                ),
                was_overridden=False,
                note=None,
            )
        )

        await session.commit()

        service = PermanentRedactionService(
            session=session,
            storage=storage,
            engine=PermanentRedactionEngine(),
        )

        with pytest.raises(
            AppError
        ) as exc_info:
            await service.process_job(
                job.id
            )

        assert (
            exc_info.value.code
            == "redaction_subject_missing"
        )

        await session.refresh(
            job
        )

        assert (
            job.status
            == ProcessingJobStatus.FAILED
        )

        result = await session.execute(
            select(
                DocumentArtifact
            ).where(
                DocumentArtifact.document_id
                == document.id,
                DocumentArtifact.kind
                == ArtifactKind.SANITIZED_DOCUMENT,
            )
        )

        assert (
            result.scalar_one_or_none()
            is None
        )

    await engine.dispose()


@pytest.mark.asyncio
async def test_image_redaction_uses_persisted_normalized_page_render(
    tmp_path: Path,
) -> None:
    """Image OCR boxes must redact the exact raster analyzed upstream."""
    from io import BytesIO

    from PIL import Image, ImageDraw

    engine, session_factory = await _database(tmp_path)
    storage = LocalEncryptedStorage(tmp_path / "storage", os.urandom(32))

    # Deliberately different original/normalized canvases expose source mismatch.
    original = Image.new("RGB", (120, 80), (255, 200, 200))
    original_buffer = BytesIO()
    original.save(original_buffer, format="PNG")
    original.close()

    normalized = Image.new("RGB", (120, 80), "white")
    draw = ImageDraw.Draw(normalized)
    draw.rectangle((75, 20, 110, 30), fill=(80, 80, 80))
    draw.rectangle((75, 44, 110, 50), fill=(80, 80, 80))
    draw.rectangle((15, 65, 50, 70), fill=(80, 80, 80))
    normalized_buffer = BytesIO()
    normalized.save(normalized_buffer, format="PNG")
    normalized.close()
    normalized_bytes = normalized_buffer.getvalue()

    boxes = {
        "ENTITY SECRET": NormalizedBoundingBox(
            x0=0.60, y0=0.20, x1=0.95, y1=0.42,
        ),
        "VISUAL SECRET": NormalizedBoundingBox(
            x0=0.60, y0=0.52, x1=0.95, y1=0.70,
        ),
        "VISIBLE PUBLIC": NormalizedBoundingBox(
            x0=0.10, y0=0.78, x1=0.45, y1=0.91,
        ),
    }

    try:
        async with session_factory() as session:
            document, job = await _base_document(
                session=session,
                storage=storage,
                source_bytes=original_buffer.getvalue(),
            )
            document.media_type = "image/png"
            document.file_extension = ".png"
            render_key = await storage.put(normalized_bytes)
            session.add(
                DocumentArtifact(
                    id=uuid4(),
                    document_id=document.id,
                    kind=ArtifactKind.PAGE_RENDER,
                    storage_key=render_key,
                    media_type="image/png",
                    byte_size=len(normalized_bytes),
                    sha256_hex=sha256(normalized_bytes).hexdigest(),
                    page_number=1,
                )
            )
            await session.commit()
            await _reviewed_document(
                session=session, document=document, boxes=boxes,
            )
            service = PermanentRedactionService(
                session=session,
                storage=storage,
                engine=PermanentRedactionEngine(),
            )
            artifact = await service.process_job(job.id)
            content = await storage.read(artifact.storage_key)
            with Image.open(BytesIO(content)) as result:
                rgb = result.convert("RGB")
                # The public background must be the normalized white, not pink.
                assert rgb.getpixel((2, 2)) == (255, 255, 255)
                # Both approved regions are black at their analyzed coordinates.
                assert rgb.getpixel((90, 25)) == (0, 0, 0)
                assert rgb.getpixel((90, 47)) == (0, 0, 0)
                # Public content outside the approved regions survives.
                assert rgb.getpixel((25, 67)) == (80, 80, 80)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_image_redaction_fails_closed_without_normalized_page_render(
    tmp_path: Path,
) -> None:
    """Never fall back to original image when OCR coordinates were normalized."""
    from io import BytesIO

    from PIL import Image

    engine, session_factory = await _database(tmp_path)
    storage = LocalEncryptedStorage(tmp_path / "storage", os.urandom(32))
    source = Image.new("RGB", (120, 80), "white")
    buffer = BytesIO()
    source.save(buffer, format="PNG")
    source.close()
    boxes = {
        key: NormalizedBoundingBox(x0=0.6, y0=0.2, x1=0.8, y1=0.3)
        for key in ("ENTITY SECRET", "VISUAL SECRET", "VISIBLE PUBLIC")
    }

    try:
        async with session_factory() as session:
            document, job = await _base_document(
                session=session, storage=storage, source_bytes=buffer.getvalue(),
            )
            document.media_type = "image/png"
            document.file_extension = ".png"
            await session.commit()
            await _reviewed_document(
                session=session, document=document, boxes=boxes,
            )
            service = PermanentRedactionService(
                session=session, storage=storage, engine=PermanentRedactionEngine(),
            )
            with pytest.raises(AppError) as error:
                await service.process_job(job.id)
            assert error.value.code == "normalized_image_missing"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_image_redaction_rejects_tampered_normalized_render_metadata(
    tmp_path: Path,
) -> None:
    """Ensure the persisted render cannot silently diverge from OCR source."""
    from io import BytesIO

    from PIL import Image

    engine, session_factory = await _database(tmp_path)
    storage = LocalEncryptedStorage(tmp_path / "storage", os.urandom(32))
    image = Image.new("RGB", (120, 80), "white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    image.close()
    content = buffer.getvalue()
    boxes = {
        key: NormalizedBoundingBox(x0=0.6, y0=0.2, x1=0.8, y1=0.3)
        for key in ("ENTITY SECRET", "VISUAL SECRET", "VISIBLE PUBLIC")
    }

    try:
        async with session_factory() as session:
            document, job = await _base_document(
                session=session, storage=storage, source_bytes=content,
            )
            document.media_type = "image/png"
            document.file_extension = ".png"
            render_key = await storage.put(content)
            session.add(
                DocumentArtifact(
                    id=uuid4(),
                    document_id=document.id,
                    kind=ArtifactKind.PAGE_RENDER,
                    storage_key=render_key,
                    media_type="image/png",
                    byte_size=len(content),
                    sha256_hex="0" * 64,
                    page_number=1,
                )
            )
            await session.commit()
            await _reviewed_document(
                session=session, document=document, boxes=boxes,
            )
            service = PermanentRedactionService(
                session=session, storage=storage, engine=PermanentRedactionEngine(),
            )
            with pytest.raises(AppError) as error:
                await service.process_job(job.id)
            assert error.value.code == "normalized_image_integrity_failed"
    finally:
        await engine.dispose()
