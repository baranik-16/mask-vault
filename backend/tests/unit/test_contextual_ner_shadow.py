"""Tests for custom contextual NER shadow isolation."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from mask_vault.core.config import Settings
from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    ExtractionManifest,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.pii import (
    service as service_module,
)
from mask_vault.modules.document_intelligence.pii.service import (
    StructuredPiiDetectionService,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)
from mask_vault.modules.ingestion.types import (
    ProcessingJobStatus,
)


class _FakeSession:
    def __init__(self) -> None:
        self.added: list[object] = []

    async def commit(self) -> None:
        return None

    async def rollback(self) -> None:
        return None

    async def refresh(
        self,
        instance: object,
        *,
        attribute_names: list[str] | None = None,
    ) -> None:
        del instance, attribute_names

    def add(
        self,
        instance: object,
    ) -> None:
        self.added.append(instance)


class _FakeStorage:
    def __init__(
        self,
        manifest: ExtractionManifest,
    ) -> None:
        self._manifest_payload = json.dumps(
            manifest.model_dump(mode="json"),
            separators=(",", ":"),
        ).encode("utf-8")

        self.written_payloads: list[bytes] = []

    async def read(
        self,
        storage_key: str,
    ) -> bytes:
        assert storage_key == "manifest-key"

        return self._manifest_payload

    async def put(
        self,
        payload: bytes,
    ) -> str:
        self.written_payloads.append(
            payload
        )

        return "detection-manifest-key"

    async def delete(
        self,
        storage_key: str,
    ) -> None:
        del storage_key


class _EmptyPatternDetector:
    def detect(
        self,
        page: Any,
    ) -> list[DetectionCandidate]:
        del page

        return []


class _StaticDetector:
    def __init__(
        self,
        detections: list[DetectionCandidate],
    ) -> None:
        self._detections = detections
        self.calls = 0

    def detect(
        self,
        page: Any,
    ) -> list[DetectionCandidate]:
        del page

        self.calls += 1

        return list(
            self._detections
        )


class _FailingDetector:
    def __init__(self) -> None:
        self.calls = 0

    def detect(
        self,
        page: Any,
    ) -> list[DetectionCandidate]:
        del page

        self.calls += 1

        raise RuntimeError(
            "shadow inference failed"
        )


def _build_manifest(
    document_id: UUID,
) -> ExtractionManifest:
    page = PageExtraction(
        render_required=False,
        page_number=1,
        width=1000.0,
        height=1400.0,
        source_coordinate_unit="points",
        content_kind=(
            PageContentKind.NATIVE_TEXT
        ),
        image_coverage_ratio=0.0,
        text_spans=[
            ExtractedTextSpan(
                granularity=(
                    TextGranularity.WORD
                ),
                text=(
                    "Alex Morgan works at "
                    "Northbridge Bank"
                ),
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.10,
                    x1=0.60,
                    y1=0.14,
                ),
                confidence=1.0,
                source=(
                    TextSource.NATIVE_PDF
                ),
            )
        ],
    )

    return ExtractionManifest(
        document_id=document_id,
        media_type="application/pdf",
        pages=[page],
    )


def _candidate(
    *,
    entity_type: EntityType,
    text: str,
    start: int,
    end: int,
    source: DetectorSource,
) -> DetectionCandidate:
    return DetectionCandidate(
        entity_type=entity_type,
        page_number=1,
        text=text,
        start=start,
        end=end,
        bbox=NormalizedBoundingBox(
            x0=0.10,
            y0=0.10,
            x1=0.30,
            y1=0.14,
        ),
        confidence=0.75,
        sources=[
            source
        ],
    )


def _build_service(
    *,
    session: _FakeSession,
    storage: _FakeStorage,
    reference_detector: object,
    shadow_detector: object | None,
    shadow_enabled: bool,
) -> StructuredPiiDetectionService:
    return StructuredPiiDetectionService(
        session=session,  # type: ignore[arg-type]
        storage=storage,  # type: ignore[arg-type]
        pattern_detector=(  # type: ignore[arg-type]
            _EmptyPatternDetector()
        ),
        presidio_detector=None,
        presidio_enabled=False,
        contextual_ner_detector=(  # type: ignore[arg-type]
            reference_detector
        ),
        contextual_ner_enabled=True,
        contextual_ner_shadow_detector=(  # type: ignore[arg-type]
            shadow_detector
        ),
        contextual_ner_shadow_enabled=(
            shadow_enabled
        ),
        contextual_address_detector=None,
        contextual_address_enabled=False,
    )


def _prepare_service(
    *,
    service: StructuredPiiDetectionService,
    document_id: UUID,
) -> SimpleNamespace:
    job = SimpleNamespace(
        id=uuid4(),
        document=SimpleNamespace(
            id=document_id,
            deleted_at=None,
        ),
        status=(
            ProcessingJobStatus.QUEUED
        ),
        stage=None,
        progress_percent=0,
        failure_code=None,
    )

    service._load_job = AsyncMock(  # type: ignore[method-assign]
        return_value=job,
    )

    service._validate_runtimes = (  # type: ignore[method-assign]
        AsyncMock()
    )

    service._load_manifest_artifact = (  # type: ignore[method-assign]
        AsyncMock(
            return_value=(
                SimpleNamespace(
                    storage_key=(
                        "manifest-key"
                    ),
                )
            ),
        )
    )

    return job


def test_contextual_shadow_is_disabled_by_default() -> None:
    field = Settings.model_fields[
        "contextual_ner_shadow_enabled"
    ]

    assert field.default is False


@pytest.mark.asyncio
async def test_disabled_shadow_detector_is_not_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()

    manifest = _build_manifest(
        document_id
    )

    session = _FakeSession()
    storage = _FakeStorage(
        manifest
    )

    reference = _StaticDetector(
        [
            _candidate(
                entity_type=(
                    EntityType.PERSON_NAME
                ),
                text="Alex Morgan",
                start=0,
                end=11,
                source=(
                    DetectorSource.CONTEXTUAL_NER
                ),
            )
        ]
    )

    shadow = _StaticDetector(
        [
            _candidate(
                entity_type=(
                    EntityType.ORGANIZATION
                ),
                text="Northbridge Bank",
                start=21,
                end=37,
                source=(
                    DetectorSource.CUSTOM_CONTEXTUAL_MODEL
                ),
            )
        ]
    )

    merged: list[
        DetectionCandidate
    ] = []

    def capture_merge(
        candidates: list[
            DetectionCandidate
        ],
    ) -> list[DetectionCandidate]:
        merged.extend(
            candidates
        )

        return list(
            candidates
        )

    monkeypatch.setattr(
        service_module,
        "merge_detection_candidates",
        capture_merge,
    )

    service = _build_service(
        session=session,
        storage=storage,
        reference_detector=reference,
        shadow_detector=shadow,
        shadow_enabled=False,
    )

    job = _prepare_service(
        service=service,
        document_id=document_id,
    )

    run = await service.process_job(
        job.id
    )

    assert shadow.calls == 0
    assert run.entity_count == 1
    assert len(merged) == 1

    assert merged[0].sources == [
        DetectorSource.CONTEXTUAL_NER
    ]


@pytest.mark.asyncio
async def test_shadow_detections_never_enter_production_merge(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = uuid4()

    manifest = _build_manifest(
        document_id
    )

    session = _FakeSession()
    storage = _FakeStorage(
        manifest
    )

    reference_candidate = _candidate(
        entity_type=(
            EntityType.PERSON_NAME
        ),
        text="Alex Morgan",
        start=0,
        end=11,
        source=(
            DetectorSource.CONTEXTUAL_NER
        ),
    )

    shadow_candidate = _candidate(
        entity_type=(
            EntityType.ORGANIZATION
        ),
        text="Northbridge Bank",
        start=21,
        end=37,
        source=(
            DetectorSource.CUSTOM_CONTEXTUAL_MODEL
        ),
    )

    reference = _StaticDetector(
        [
            reference_candidate
        ]
    )

    shadow = _StaticDetector(
        [
            shadow_candidate
        ]
    )

    merged: list[
        DetectionCandidate
    ] = []

    def capture_merge(
        candidates: list[
            DetectionCandidate
        ],
    ) -> list[DetectionCandidate]:
        merged.extend(
            candidates
        )

        return list(
            candidates
        )

    monkeypatch.setattr(
        service_module,
        "merge_detection_candidates",
        capture_merge,
    )

    service = _build_service(
        session=session,
        storage=storage,
        reference_detector=reference,
        shadow_detector=shadow,
        shadow_enabled=True,
    )

    job = _prepare_service(
        service=service,
        document_id=document_id,
    )

    caplog.set_level(
        "INFO",
        logger=service_module.logger.name,
    )

    run = await service.process_job(
        job.id
    )

    assert reference.calls == 1
    assert shadow.calls == 1

    assert run.entity_count == 1

    assert merged == [
        reference_candidate
    ]

    assert all(
        DetectorSource.CUSTOM_CONTEXTUAL_MODEL
        not in item.sources
        for item in merged
    )

    persisted = json.loads(
        storage.written_payloads[
            -1
        ].decode("utf-8")
    )

    assert len(
        persisted["entities"]
    ) == 1

    assert persisted["entities"][0][
        "sources"
    ] == [
        DetectorSource.CONTEXTUAL_NER.value
    ]

    shadow_log_records = [
        record
        for record in caplog.records
        if record.getMessage()
        == "custom_contextual_shadow_completed"
    ]

    assert len(shadow_log_records) == 1

    shadow_log_record = shadow_log_records[0]

    assert shadow_log_record.pages_evaluated == 1
    assert shadow_log_record.reference_entity_count == 1
    assert shadow_log_record.shadow_entity_count == 1
    assert shadow_log_record.exact_overlap_count == 0
    assert shadow_log_record.exact_boundary_overlap_count == 0

    assert (
        shadow_log_record.reference_same_type_overlap_count
        == 0
    )

    assert shadow_log_record.reference_type_counts == {
        EntityType.PERSON_NAME.value: 1,
    }

    assert shadow_log_record.shadow_type_counts == {
        EntityType.ORGANIZATION.value: 1,
    }

    assert shadow_log_record.reference_only_count == 1
    assert shadow_log_record.shadow_only_count == 1
    assert shadow_log_record.failure_count == 0

    serialized_shadow_log = repr(
        shadow_log_record.__dict__
    )

    assert "Alex Morgan" not in serialized_shadow_log
    assert "Northbridge Bank" not in serialized_shadow_log

    forbidden_extra_keys = {
        "text",
        "start",
        "end",
        "offset",
        "offsets",
        "span",
        "spans",
        "candidate",
        "candidates",
        "entity_text",
    }

    assert forbidden_extra_keys.isdisjoint(
        shadow_log_record.__dict__
    )


@pytest.mark.asyncio
async def test_shadow_inference_failure_is_fail_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()

    manifest = _build_manifest(
        document_id
    )

    session = _FakeSession()
    storage = _FakeStorage(
        manifest
    )

    reference_candidate = _candidate(
        entity_type=(
            EntityType.PERSON_NAME
        ),
        text="Alex Morgan",
        start=0,
        end=11,
        source=(
            DetectorSource.CONTEXTUAL_NER
        ),
    )

    reference = _StaticDetector(
        [
            reference_candidate
        ]
    )

    shadow = _FailingDetector()

    merged: list[
        DetectionCandidate
    ] = []

    def capture_merge(
        candidates: list[
            DetectionCandidate
        ],
    ) -> list[DetectionCandidate]:
        merged.extend(
            candidates
        )

        return list(
            candidates
        )

    monkeypatch.setattr(
        service_module,
        "merge_detection_candidates",
        capture_merge,
    )

    service = _build_service(
        session=session,
        storage=storage,
        reference_detector=reference,
        shadow_detector=shadow,
        shadow_enabled=True,
    )

    job = _prepare_service(
        service=service,
        document_id=document_id,
    )

    run = await service.process_job(
        job.id
    )

    assert shadow.calls == 1

    assert run.entity_count == 1

    assert merged == [
        reference_candidate
    ]

    assert (
        job.status
        is ProcessingJobStatus.QUEUED
    )

    assert job.failure_code is None