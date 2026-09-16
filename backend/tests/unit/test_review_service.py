"""Service tests for persisted human review decisions."""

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
from mask_vault.modules.review.service import (
    HumanReviewService,
    HumanReviewValidationError,
)
from mask_vault.modules.review.types import (
    ReviewDecisionInput,
    ReviewSubmission,
)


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
        filename="review-test.png",
        file=buffer,
        headers=Headers(
            {
                "content-type": "image/png",
            }
        ),
    )


@pytest.mark.asyncio
async def test_review_service_persists_human_decisions(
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
            validator=DocumentUploadValidator(
                settings
            ),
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
                detector_sources=[
                    "test_detector",
                ],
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

        policy_service = PurposePolicyService(
            session=session,
            evaluator=PurposePolicyEvaluator(),
        )

        policy_run = await policy_service.process_job(
            job.id
        )

        assert len(policy_run.decisions) == 2

        retain_decision = next(
            decision
            for decision in policy_run.decisions
            if decision.action
            == PolicyAction.RETAIN.value
        )

        review_decision = next(
            decision
            for decision in policy_run.decisions
            if decision.action
            == PolicyAction.REVIEW.value
        )

        review_service = HumanReviewService(
            session=session,
        )

        submission = ReviewSubmission(
            policy_evaluation_run_id=policy_run.id,
            decisions=[
                ReviewDecisionInput(
                    policy_decision_id=retain_decision.id,
                    final_action=PolicyAction.RETAIN,
                ),
                ReviewDecisionInput(
                    policy_decision_id=review_decision.id,
                    final_action=PolicyAction.REDACT,
                    note=(
                        "Reviewer resolved the QR code "
                        "to redaction."
                    ),
                ),
            ],
        )

        review_run = await review_service.submit(
            document.id,
            submission,
        )

        assert review_run.document_id == document.id

        assert (
            review_run.policy_evaluation_run_id
            == policy_run.id
        )

        assert review_run.decision_count == 2
        assert review_run.override_count == 1

        refreshed_job = await ingestion.get_job(
            job.id
        )

        assert (
            refreshed_job.status
            == ProcessingJobStatus.QUEUED
        )

        assert (
            refreshed_job.stage
            == ProcessingStage.REDACTION
        )

        assert (
            refreshed_job.progress_percent
            == 90
        )

        await session.refresh(
            document
        )

        assert (
            document.status
            == DocumentStatus.PROCESSING
        )

        assert len(review_run.decisions) == 2

        reviewed = {
            decision.policy_decision_id: decision
            for decision in review_run.decisions
        }

        retained = reviewed[
            retain_decision.id
        ]

        assert (
            retained.proposed_action
            == PolicyAction.RETAIN.value
        )

        assert (
            retained.final_action
            == PolicyAction.RETAIN.value
        )

        assert retained.was_overridden is False

        redacted = reviewed[
            review_decision.id
        ]

        assert (
            redacted.proposed_action
            == PolicyAction.REVIEW.value
        )

        assert (
            redacted.final_action
            == PolicyAction.REDACT.value
        )

        assert redacted.was_overridden is True

        assert redacted.note == (
            "Reviewer resolved the QR code "
            "to redaction."
        )

        # Human review must not mutate the
        # original policy recommendation.
        assert (
            retain_decision.action
            == PolicyAction.RETAIN.value
        )

        assert (
            review_decision.action
            == PolicyAction.REVIEW.value
        )

        latest = await review_service.get_latest(
            document.id
        )

        assert latest is not None
        assert latest.id == review_run.id
        assert len(latest.decisions) == 2

        with pytest.raises(
            HumanReviewValidationError,
            match="already been reviewed",
        ):
            await review_service.submit(
                document.id,
                submission,
            )

    await engine.dispose()