"""Deterministic purpose-aware privacy evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from mask_vault.models.detection import DetectedEntity
from mask_vault.models.vision import DetectedVisualRegion
from mask_vault.modules.document_intelligence.pii.types import EntityType
from mask_vault.modules.document_intelligence.vision.types import VisualRegionType
from mask_vault.modules.ingestion.types import SharingPurpose
from mask_vault.modules.policy.rules import (
    get_entity_rule,
    get_visual_rule,
)
from mask_vault.modules.policy.types import (
    PolicyDecision,
    PolicyEvaluationResult,
    PolicySubjectKind,
)


class PurposePolicyEvaluator:
    """Apply deterministic privacy rules to detected document regions."""

    def evaluate(
        self,
        *,
        document_id: UUID,
        sharing_purpose: SharingPurpose,
        entities: Sequence[DetectedEntity],
        visual_regions: Sequence[DetectedVisualRegion],
    ) -> PolicyEvaluationResult:
        """Evaluate textual and visual detections for the sharing purpose."""

        decisions: list[PolicyDecision] = []

        for entity in entities:
            decisions.append(
                self._evaluate_entity(
                    sharing_purpose=sharing_purpose,
                    entity=entity,
                )
            )

        for region in visual_regions:
            decisions.append(
                self._evaluate_visual_region(
                    sharing_purpose=sharing_purpose,
                    region=region,
                )
            )

        decisions.sort(
            key=lambda decision: (
                decision.page_number,
                decision.subject_kind.value,
                str(decision.subject_id),
            )
        )

        return PolicyEvaluationResult(
            document_id=document_id,
            sharing_purpose=sharing_purpose,
            decisions=decisions,
        )

    @staticmethod
    def _evaluate_entity(
        *,
        sharing_purpose: SharingPurpose,
        entity: DetectedEntity,
    ) -> PolicyDecision:
        try:
            entity_type = EntityType(entity.entity_type)
            rule = get_entity_rule(
                sharing_purpose,
                entity_type,
            )
        except ValueError:
            from mask_vault.modules.policy.types import PolicyAction

            return PolicyDecision(
                subject_id=entity.id,
                page_number=entity.page_number,
                confidence=entity.confidence,
                sharing_purpose=sharing_purpose,
                subject_kind=PolicySubjectKind.ENTITY,
                subject_type=entity.entity_type,
                action=PolicyAction.REVIEW,
                rule_id="fallback.review",
                rationale=(
                    "The detected entity type is not recognised by the "
                    "current policy taxonomy; human review is required."
                ),
            )

        return PolicyDecision(
            subject_id=entity.id,
            page_number=entity.page_number,
            confidence=entity.confidence,
            sharing_purpose=sharing_purpose,
            subject_kind=PolicySubjectKind.ENTITY,
            subject_type=entity_type.value,
            action=rule.action,
            rule_id=rule.rule_id,
            rationale=rule.rationale,
        )

    @staticmethod
    def _evaluate_visual_region(
        *,
        sharing_purpose: SharingPurpose,
        region: DetectedVisualRegion,
    ) -> PolicyDecision:
        try:
            region_type = VisualRegionType(region.region_type)
            rule = get_visual_rule(
                sharing_purpose,
                region_type,
            )
        except ValueError:
            from mask_vault.modules.policy.types import PolicyAction

            return PolicyDecision(
                subject_id=region.id,
                page_number=region.page_number,
                confidence=region.confidence,
                sharing_purpose=sharing_purpose,
                subject_kind=PolicySubjectKind.VISUAL_REGION,
                subject_type=region.region_type,
                action=PolicyAction.REVIEW,
                rule_id="fallback.review",
                rationale=(
                    "The detected visual region type is not recognised by "
                    "the current policy taxonomy; human review is required."
                ),
            )

        return PolicyDecision(
            subject_id=region.id,
            page_number=region.page_number,
            confidence=region.confidence,
            sharing_purpose=sharing_purpose,
            subject_kind=PolicySubjectKind.VISUAL_REGION,
            subject_type=region_type.value,
            action=rule.action,
            rule_id=rule.rule_id,
            rationale=rule.rationale,
        )