"""Coordinate-aware local entity detection and protected persistence."""

from __future__ import annotations

import asyncio
import json
from hashlib import sha256
from logging import getLogger
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from PIL import Image
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.exceptions import AppError, ResourceNotFoundError
from mask_vault.models.artifact import ArtifactKind, DocumentArtifact
from mask_vault.models.base import utc_now
from mask_vault.models.detection import DetectedEntity, EntityDetectionRun
from mask_vault.models.job import ProcessingJob
from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractionManifest,
)
from mask_vault.modules.document_intelligence.layout.builder import (
    LayoutRepresentationBuilder,
)
from mask_vault.modules.document_intelligence.layout.entity_evidence import (
    LayoutEntityEvidenceDetector,
)
from mask_vault.modules.document_intelligence.layout.layoutlmv3 import (
    LayoutLMv3Runtime,
)
from mask_vault.modules.document_intelligence.layout.learned_detector import (
    LearnedLayoutEntityDetector,
)
from mask_vault.modules.document_intelligence.layout.page_images import (
    DocumentPageImageProvider,
)
from mask_vault.modules.document_intelligence.layout.relations import (
    LabelValueRelationDetector,
)
from mask_vault.modules.document_intelligence.pii.contextual_address import (
    ContextualAddressDetector,
)
from mask_vault.modules.document_intelligence.pii.contextual_ner import (
    ContextualNerDetector,
)

if TYPE_CHECKING:
    from mask_vault.modules.document_intelligence.pii.custom_contextual_model import (
        CustomContextualPiiDetector,
    )
from mask_vault.modules.document_intelligence.pii.merge import (
    merge_detection_candidates,
)
from mask_vault.modules.document_intelligence.pii.presidio_detector import (
    PresidioStructuredDetector,
)
from mask_vault.modules.document_intelligence.pii.structured import (
    StructuredPatternDetector,
)
from mask_vault.modules.document_intelligence.pii.text_index import (
    PageTextIndex,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectionManifest,
)
from mask_vault.modules.ingestion.storage import DocumentStorage
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    ProcessingJobStatus,
    ProcessingStage,
)

logger = getLogger(__name__)

_DETECTOR_VERSION = "local-entity-detection-v3"


class StructuredPiiDetectionService:
    """Run local entity detectors without storing plaintext PII in PostgreSQL."""

    def __init__(
        self,
        *,
        session: AsyncSession,
        storage: DocumentStorage,
        pattern_detector: StructuredPatternDetector,
        presidio_detector: PresidioStructuredDetector | None,
        presidio_enabled: bool,
        contextual_ner_detector: ContextualNerDetector | None = None,
        contextual_ner_enabled: bool = False,
        contextual_ner_shadow_detector: CustomContextualPiiDetector | None = None,
        contextual_ner_shadow_enabled: bool = False,
        contextual_address_detector: ContextualAddressDetector | None = None,
        contextual_address_enabled: bool = False,
        layout_builder: LayoutRepresentationBuilder | None = None,
        layout_relation_detector: LabelValueRelationDetector | None = None,
        layout_entity_evidence_detector: LayoutEntityEvidenceDetector | None = None,
        layout_relation_enabled: bool = False,
        layout_model_runtime: LayoutLMv3Runtime | None = None,
        learned_layout_detector: LearnedLayoutEntityDetector | None = None,
        layout_page_image_provider: DocumentPageImageProvider | None = None,
        layout_model_enabled: bool = False,
    ) -> None:
        self._session = session
        self._storage = storage

        self._pattern_detector = pattern_detector

        self._presidio_detector = presidio_detector
        self._presidio_enabled = presidio_enabled

        self._contextual_ner_detector = contextual_ner_detector
        self._contextual_ner_enabled = contextual_ner_enabled

        self._contextual_ner_shadow_detector = contextual_ner_shadow_detector
        self._contextual_ner_shadow_enabled = contextual_ner_shadow_enabled

        self._contextual_address_detector = contextual_address_detector
        self._contextual_address_enabled = contextual_address_enabled

        self._layout_builder = layout_builder
        self._layout_relation_detector = layout_relation_detector
        self._layout_entity_evidence_detector = layout_entity_evidence_detector
        self._layout_relation_enabled = layout_relation_enabled

        self._layout_model_runtime = layout_model_runtime
        self._learned_layout_detector = learned_layout_detector
        self._layout_page_image_provider = layout_page_image_provider
        self._layout_model_enabled = layout_model_enabled

    async def process_job(
        self,
        job_id: UUID,
    ) -> EntityDetectionRun:
        """Run enabled local detectors over the protected extraction manifest."""

        started = perf_counter()

        job = await self._load_job(job_id)
        document = job.document

        if document.deleted_at is not None:
            raise AppError(
                code="document_unavailable",
                message="The document is no longer available for processing.",
                status_code=409,
            )

        job.status = ProcessingJobStatus.RUNNING
        job.stage = ProcessingStage.DETECTION
        job.progress_percent = 55

        await self._session.commit()

        await self._validate_runtimes(job_id)

        manifest_artifact = await self._load_manifest_artifact(document.id)

        manifest = ExtractionManifest.model_validate_json(
            await self._storage.read(manifest_artifact.storage_key)
        )

        protected_storage_key: str | None = None

        page_images: dict[int, Image.Image] = {}

        try:
            if self._layout_model_enabled:
                image_provider = self._layout_page_image_provider

                if image_provider is None:
                    raise AppError(
                        code="layout_model_runtime_unavailable",
                        message=(
                            "Local learned layout analysis is enabled "
                            "but its page-image provider is unavailable."
                        ),
                        status_code=503,
                    )

                pages_requiring_images = {
                    page.page_number for page in manifest.pages if page.text_spans
                }

                page_images = await image_provider.load_pages(
                    document=document,
                    page_numbers=pages_requiring_images,
                )

            candidates: list[DetectionCandidate] = []

            shadow_pages_evaluated = 0
            shadow_reference_count = 0
            shadow_candidate_count = 0
            shadow_exact_overlap = 0
            shadow_exact_boundary_overlap = 0
            shadow_reference_same_type_overlap = 0
            shadow_reference_type_counts: dict[str, int] = {}
            shadow_candidate_type_counts: dict[str, int] = {}
            shadow_failures = 0

            for page in manifest.pages:
                index = PageTextIndex.from_page(page)

                candidates.extend(self._pattern_detector.detect(index))

                if self._presidio_enabled and self._presidio_detector is not None:
                    candidates.extend(
                        await asyncio.to_thread(
                            self._presidio_detector.detect,
                            index,
                        )
                    )

                contextual_ner_candidates: list[DetectionCandidate] = []

                if (
                    self._contextual_ner_enabled
                    and self._contextual_ner_detector is not None
                ):
                    contextual_ner_candidates = await asyncio.to_thread(
                        self._contextual_ner_detector.detect,
                        index,
                    )

                    candidates.extend(
                        contextual_ner_candidates
                    )

                if (
                    self._contextual_ner_shadow_enabled
                    and self._contextual_ner_shadow_detector is not None
                ):
                    try:
                        shadow_candidates = await asyncio.to_thread(
                            self._contextual_ner_shadow_detector.detect,
                            index,
                        )

                    except Exception:
                        shadow_failures += 1

                        logger.warning(
                            "custom_contextual_shadow_inference_failed",
                            extra={
                                "document_id": str(document.id),
                                "job_id": str(job.id),
                                "page_number": page.page_number,
                            },
                        )

                    else:
                        reference_keys = {
                            (
                                item.entity_type.value,
                                item.start,
                                item.end,
                            )
                            for item in contextual_ner_candidates
                        }

                        shadow_keys = {
                            (
                                item.entity_type.value,
                                item.start,
                                item.end,
                            )
                            for item in shadow_candidates
                        }

                        shadow_pages_evaluated += 1
                        shadow_reference_count += len(
                            reference_keys
                        )
                        shadow_candidate_count += len(
                            shadow_keys
                        )
                        shadow_exact_overlap += len(
                            reference_keys & shadow_keys
                        )

                        reference_spans = {
                            (start, end)
                            for _, start, end in reference_keys
                        }
                        shadow_spans = {
                            (start, end)
                            for _, start, end in shadow_keys
                        }

                        shadow_exact_boundary_overlap += len(
                            reference_spans & shadow_spans
                        )

                        for entity_type, _, _ in reference_keys:
                            shadow_reference_type_counts[entity_type] = (
                                shadow_reference_type_counts.get(
                                    entity_type,
                                    0,
                                )
                                + 1
                            )

                        for entity_type, _, _ in shadow_keys:
                            shadow_candidate_type_counts[entity_type] = (
                                shadow_candidate_type_counts.get(
                                    entity_type,
                                    0,
                                )
                                + 1
                            )

                        for (
                            reference_type,
                            reference_start,
                            reference_end,
                        ) in reference_keys:
                            if any(
                                reference_type == shadow_type
                                and reference_start < shadow_end
                                and shadow_start < reference_end
                                for (
                                    shadow_type,
                                    shadow_start,
                                    shadow_end,
                                ) in shadow_keys
                            ):
                                shadow_reference_same_type_overlap += 1

                if (
                    self._contextual_address_enabled
                    and self._contextual_address_detector is not None
                ):
                    candidates.extend(self._contextual_address_detector.detect(index))

                if not (self._layout_relation_enabled or self._layout_model_enabled):
                    continue

                layout_builder = self._layout_builder

                if layout_builder is None:
                    raise AppError(
                        code="layout_runtime_unavailable",
                        message=(
                            "Local layout analysis is enabled "
                            "but its representation builder is unavailable."
                        ),
                        status_code=503,
                    )

                layout_page = layout_builder.build_page(page)

                if self._layout_relation_enabled:
                    relation_detector = self._layout_relation_detector

                    entity_evidence_detector = self._layout_entity_evidence_detector

                    if relation_detector is None or entity_evidence_detector is None:
                        raise AppError(
                            code="layout_runtime_unavailable",
                            message=(
                                "Local deterministic layout analysis is enabled but unavailable."
                            ),
                            status_code=503,
                        )

                    layout_page = relation_detector.enrich_page(layout_page)

                    candidates.extend(
                        entity_evidence_detector.detect(
                            page,
                            layout_page,
                        )
                    )

                if not (self._layout_model_enabled and layout_page.tokens):
                    continue

                layout_model_runtime = self._layout_model_runtime

                learned_layout_detector = self._learned_layout_detector

                if layout_model_runtime is None or learned_layout_detector is None:
                    raise AppError(
                        code="layout_model_runtime_unavailable",
                        message=(
                            "Local learned layout analysis is enabled "
                            "but its validated runtime artifact "
                            "is unavailable."
                        ),
                        status_code=503,
                    )

                image = page_images.get(page.page_number)

                if image is None:
                    raise AppError(
                        code="layout_page_render_unavailable",
                        message=("A local page image is required for learned layout analysis."),
                        status_code=503,
                    )

                features = await asyncio.to_thread(
                    layout_model_runtime.extract_token_features,
                    image=image,
                    page=layout_page,
                )

                candidates.extend(
                    learned_layout_detector.detect(
                        extraction_page=page,
                        layout_page=layout_page,
                        features=features,
                    )
                )

            entities = merge_detection_candidates(candidates)

            completed_at = utc_now()
            run_id = uuid4()

            protected_manifest = DetectionManifest(
                document_id=document.id,
                run_id=run_id,
                entities=entities,
            )

            protected_bytes = json.dumps(
                protected_manifest.model_dump(mode="json"),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")

            protected_storage_key = await self._storage.put(protected_bytes)

            run = EntityDetectionRun(
                id=run_id,
                document_id=document.id,
                schema_version=(protected_manifest.schema_version),
                detector_version=_DETECTOR_VERSION,
                entity_count=len(entities),
                processing_duration_ms=max(
                    0,
                    round((perf_counter() - started) * 1000),
                ),
                completed_at=completed_at,
            )

            self._session.add(run)

            self._session.add(
                DocumentArtifact(
                    document_id=document.id,
                    kind=(ArtifactKind.DETECTION_MANIFEST),
                    storage_key=protected_storage_key,
                    media_type="application/json",
                    byte_size=len(protected_bytes),
                    sha256_hex=sha256(protected_bytes).hexdigest(),
                    page_number=None,
                )
            )

            for entity in entities:
                self._session.add(
                    DetectedEntity(
                        run_id=run.id,
                        page_number=(entity.page_number),
                        entity_type=(entity.entity_type.value),
                        confidence=(entity.confidence),
                        bbox_x0=(entity.bbox.x0),
                        bbox_y0=(entity.bbox.y0),
                        bbox_x1=(entity.bbox.x1),
                        bbox_y1=(entity.bbox.y1),
                        detector_sources=[source.value for source in entity.sources],
                    )
                )

            job.status = ProcessingJobStatus.QUEUED

            job.stage = ProcessingStage.DETECTION

            job.progress_percent = 65
            job.failure_code = None

            await self._session.commit()

            await self._session.refresh(
                run,
                attribute_names=["entities"],
            )

            if self._contextual_ner_shadow_enabled:
                logger.info(
                    "custom_contextual_shadow_completed",
                    extra={
                        "document_id": str(document.id),
                        "job_id": str(job.id),
                        "pages_evaluated": shadow_pages_evaluated,
                        "reference_entity_count": shadow_reference_count,
                        "shadow_entity_count": shadow_candidate_count,
                        "exact_overlap_count": shadow_exact_overlap,
                        "exact_boundary_overlap_count": (
                            shadow_exact_boundary_overlap
                        ),
                        "reference_same_type_overlap_count": (
                            shadow_reference_same_type_overlap
                        ),
                        "reference_type_counts": dict(
                            sorted(
                                shadow_reference_type_counts.items()
                            )
                        ),
                        "shadow_type_counts": dict(
                            sorted(
                                shadow_candidate_type_counts.items()
                            )
                        ),
                        "reference_only_count": max(
                            0,
                            shadow_reference_count
                            - shadow_exact_overlap,
                        ),
                        "shadow_only_count": max(
                            0,
                            shadow_candidate_count
                            - shadow_exact_overlap,
                        ),
                        "failure_count": shadow_failures,
                    },
                )

            logger.info(
                "local_entity_detection_completed",
                extra={
                    "document_id": str(document.id),
                    "job_id": str(job.id),
                    "entity_count": len(entities),
                    "detector_version": (_DETECTOR_VERSION),
                    "presidio_enabled": (self._presidio_enabled),
                    "contextual_ner_enabled": (self._contextual_ner_enabled),
                    "contextual_ner_shadow_enabled": (
                        self._contextual_ner_shadow_enabled
                    ),
                    "contextual_address_enabled": (self._contextual_address_enabled),
                    "layout_relation_enabled": (self._layout_relation_enabled),
                    "layout_model_enabled": (self._layout_model_enabled),
                },
            )

            return run

        except Exception as exc:
            await self._session.rollback()

            if protected_storage_key is not None:
                try:
                    await self._storage.delete(protected_storage_key)

                except Exception:
                    logger.warning(
                        "detection_manifest_cleanup_failed",
                        extra={
                            "job_id": str(job_id),
                        },
                    )

            failure_code = (
                exc.code
                if isinstance(
                    exc,
                    AppError,
                )
                else "pii_detection_failed"
            )

            await self._mark_failed(
                job_id,
                failure_code,
            )

            if isinstance(
                exc,
                AppError,
            ):
                raise

            raise AppError(
                code="pii_detection_failed",
                message=("The document could not complete local entity detection."),
                status_code=500,
            ) from exc

        finally:
            if self._layout_page_image_provider is not None:
                self._layout_page_image_provider.close_pages(page_images)

    async def _validate_runtimes(
        self,
        job_id: UUID,
    ) -> None:
        """Validate all enabled local detector dependencies."""

        if self._presidio_enabled and self._presidio_detector is None:
            await self._runtime_unavailable(
                job_id=job_id,
                code="pii_runtime_unavailable",
                message=("Local PII detection runtime is required."),
            )

        if self._contextual_ner_enabled and self._contextual_ner_detector is None:
            await self._runtime_unavailable(
                job_id=job_id,
                code=("contextual_ner_runtime_unavailable"),
                message=("Local contextual NER is enabled but unavailable."),
            )

        if self._contextual_address_enabled and self._contextual_address_detector is None:
            await self._runtime_unavailable(
                job_id=job_id,
                code=("contextual_address_runtime_unavailable"),
                message=("Local contextual address detection is enabled but unavailable."),
            )

        if self._layout_relation_enabled and (
            self._layout_builder is None
            or self._layout_relation_detector is None
            or self._layout_entity_evidence_detector is None
        ):
            await self._runtime_unavailable(
                job_id=job_id,
                code="layout_runtime_unavailable",
                message=("Local deterministic layout analysis is enabled but unavailable."),
            )

        if self._layout_model_enabled and (
            self._layout_builder is None
            or self._layout_model_runtime is None
            or self._learned_layout_detector is None
            or self._layout_page_image_provider is None
        ):
            await self._runtime_unavailable(
                job_id=job_id,
                code=("layout_model_runtime_unavailable"),
                message=(
                    "Local learned layout analysis is "
                    "enabled but its validated runtime "
                    "artifact is unavailable."
                ),
            )

    async def _runtime_unavailable(
        self,
        *,
        job_id: UUID,
        code: str,
        message: str,
    ) -> None:
        """Record a controlled runtime dependency failure."""

        await self._mark_failed(
            job_id,
            code,
        )

        raise AppError(
            code=code,
            message=message,
            status_code=503,
        )

    async def get_latest_run(
        self,
        document_id: UUID,
    ) -> EntityDetectionRun:
        """Return the latest safe entity-detection result."""

        result = await self._session.execute(
            select(EntityDetectionRun)
            .where(EntityDetectionRun.document_id == document_id)
            .order_by(desc(EntityDetectionRun.completed_at))
            .limit(1)
        )

        run = result.scalar_one_or_none()

        if run is None:
            raise ResourceNotFoundError("entity_detection_run")

        await self._session.refresh(
            run,
            attribute_names=["entities"],
        )

        return run

    async def _load_job(
        self,
        job_id: UUID,
    ) -> ProcessingJob:
        result = await self._session.execute(
            select(ProcessingJob).where(ProcessingJob.id == job_id)
        )

        job = result.scalar_one_or_none()

        if job is None:
            raise ResourceNotFoundError("processing_job")

        await self._session.refresh(
            job,
            attribute_names=["document"],
        )

        return job

    async def _load_manifest_artifact(
        self,
        document_id: UUID,
    ) -> DocumentArtifact:
        result = await self._session.execute(
            select(DocumentArtifact)
            .where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.kind == ArtifactKind.EXTRACTION_MANIFEST,
            )
            .order_by(desc(DocumentArtifact.created_at))
            .limit(1)
        )

        artifact = result.scalar_one_or_none()

        if artifact is None:
            raise ResourceNotFoundError("extraction_manifest")

        return artifact

    async def _mark_failed(
        self,
        job_id: UUID,
        failure_code: str,
    ) -> None:
        try:
            result = await self._session.execute(
                select(ProcessingJob).where(ProcessingJob.id == job_id)
            )

            job = result.scalar_one_or_none()

            if job is None:
                return

            await self._session.refresh(
                job,
                attribute_names=["document"],
            )

            if job.document.deleted_at is not None:
                job.status = ProcessingJobStatus.CANCELLED

                job.failure_code = "document_deleted"

            else:
                job.status = ProcessingJobStatus.FAILED

                job.failure_code = failure_code

                job.document.status = DocumentStatus.FAILED

            job.completed_at = utc_now()

            await self._session.commit()

        except Exception:
            await self._session.rollback()

            logger.exception(
                "pii_detection_failure_state_update_failed",
                extra={
                    "job_id": str(job_id),
                },
            )
