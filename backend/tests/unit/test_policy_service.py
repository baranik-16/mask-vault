"""Service tests for persisted purpose-aware privacy evaluation."""

import os
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import UploadFile
from PIL import Image
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from starlette.datastructures import Headers

from mask_vault.core.config import Settings
from mask_vault.models import (
    Base,
    DetectedEntity,
    DetectedVisualRegion,
    EntityDetectionRun,
    VisualDetectionRun,
)
from mask_vault.models.base import utc_now
from mask_vault.modules.document_intelligence.pii.types import EntityType
from mask_vault.modules.document_intelligence.vision.types import VisualRegionType
from mask_vault.modules.ingestion.service import DocumentIngestionService
from mask_vault.modules.ingestion.storage import LocalEncryptedStorage
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    DocumentType,
    ProcessingJobStatus,
    ProcessingStage,
    SharingPurpose,
)
from mask_vault.modules.ingestion.validator import DocumentUploadValidator
from mask_vault.modules.policy.evaluator import PurposePolicyEvaluator
from mask_vault.modules.policy.service import PurposePolicyService
from mask_vault.modules.policy.types import PolicyAction


def _image_upload() -> UploadFile:
    image = Image.new(
        "RGB",
        (800, 600),
        "white",
    )

    buffer = BytesIO()
    image.save(
        buffer,
        format="PNG",
    )
    buffer.seek(0)

    return UploadFile(
        filename="policy-test.png",
        file=buffer,
        headers=Headers(
            {
                "content-type": "image/png",
            }
        ),
    )


@pytest.mark.asyncio
async def test_policy_service_persists_decisions_and_queues_review(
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

        entity_run = EntityDetectionRun(
            document_id=document.id,
            schema_version="1.0",
            detector_version="test-entity-detector",
            entity_count=1,
            processing_duration_ms=10,
            completed_at=utc_now(),
        )

        session.add(entity_run)
        await session.flush()

        session.add(
            DetectedEntity(
                run_id=entity_run.id,
                page_number=1,
                entity_type=EntityType.ADDRESS.value,
                confidence=0.95,
                bbox_x0=0.10,
                bbox_y0=0.10,
                bbox_x1=0.50,
                bbox_y1=0.20,
                detector_sources=["test_detector"],
            )
        )

        visual_run = VisualDetectionRun(
            document_id=document.id,
            schema_version="1.0",
            detector_version="test-visual-detector",
            region_count=1,
            processing_duration_ms=8,
            completed_at=utc_now(),
        )

        session.add(visual_run)
        await session.flush()

        session.add(
            DetectedVisualRegion(
                run_id=visual_run.id,
                page_number=1,
                region_type=VisualRegionType.QR_CODE.value,
                confidence=0.90,
                bbox_x0=0.60,
                bbox_y0=0.10,
                bbox_x1=0.80,
                bbox_y1=0.30,
                detector_source="test_detector",
            )
        )

        await session.commit()

        service = PurposePolicyService(
            session=session,
            evaluator=PurposePolicyEvaluator(),
        )

        run = await service.process_job(
            job.id
        )

        assert run.document_id == document.id
        assert run.sharing_purpose == SharingPurpose.PROOF_OF_ADDRESS.value

        assert run.decision_count == 2
        assert run.retain_count == 1
        assert run.redact_count == 0
        assert run.review_count == 1

        assert len(run.decisions) == 2

        actions = {
            decision.action
            for decision in run.decisions
        }

        assert actions == {
            PolicyAction.RETAIN.value,
            PolicyAction.REVIEW.value,
        }

        refreshed_job = await ingestion.get_job(
            job.id
        )

        assert refreshed_job.status == ProcessingJobStatus.AWAITING_REVIEW
        assert refreshed_job.stage == ProcessingStage.HUMAN_REVIEW
        assert refreshed_job.progress_percent == 85

        await session.refresh(document)

        assert document.status == DocumentStatus.AWAITING_REVIEW

        latest = await service.get_latest_run(
            document.id
        )

        assert latest.id == run.id
        assert len(latest.decisions) == 2

    await engine.dispose()