"""Tests for deterministic purpose-aware policy evaluation."""

from uuid import uuid4

from mask_vault.models.detection import DetectedEntity
from mask_vault.models.vision import DetectedVisualRegion
from mask_vault.modules.document_intelligence.pii.types import EntityType
from mask_vault.modules.document_intelligence.vision.types import VisualRegionType
from mask_vault.modules.ingestion.types import SharingPurpose
from mask_vault.modules.policy.evaluator import PurposePolicyEvaluator
from mask_vault.modules.policy.types import (
    PolicyAction,
    PolicySubjectKind,
)


def _entity(
    entity_type: str,
    *,
    page_number: int = 1,
    confidence: float = 0.95,
) -> DetectedEntity:
    return DetectedEntity(
        id=uuid4(),
        run_id=uuid4(),
        page_number=page_number,
        entity_type=entity_type,
        confidence=confidence,
        bbox_x0=0.10,
        bbox_y0=0.20,
        bbox_x1=0.30,
        bbox_y1=0.40,
        detector_sources=["structured_pattern"],
    )


def _visual_region(
    region_type: str,
    *,
    page_number: int = 1,
    confidence: float = 0.90,
) -> DetectedVisualRegion:
    return DetectedVisualRegion(
        id=uuid4(),
        run_id=uuid4(),
        page_number=page_number,
        region_type=region_type,
        confidence=confidence,
        bbox_x0=0.50,
        bbox_y0=0.20,
        bbox_x1=0.70,
        bbox_y1=0.40,
        detector_source="test_detector",
    )


def test_evaluate_combines_entity_and_visual_decisions() -> None:
    evaluator = PurposePolicyEvaluator()
    document_id = uuid4()

    name = _entity(
        EntityType.PERSON_NAME.value,
        page_number=1,
    )
    account = _entity(
        EntityType.ACCOUNT_NUMBER.value,
        page_number=1,
    )
    qr_code = _visual_region(
        VisualRegionType.QR_CODE.value,
        page_number=2,
    )

    result = evaluator.evaluate(
        document_id=document_id,
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        entities=[name, account],
        visual_regions=[qr_code],
    )

    assert result.document_id == document_id
    assert result.sharing_purpose == SharingPurpose.PROOF_OF_ADDRESS
    assert len(result.decisions) == 3

    decisions_by_id = {
        decision.subject_id: decision
        for decision in result.decisions
    }

    assert decisions_by_id[name.id].action == PolicyAction.RETAIN
    assert decisions_by_id[account.id].action == PolicyAction.REDACT
    assert decisions_by_id[qr_code.id].action == PolicyAction.REVIEW


def test_entity_decision_preserves_safe_detection_metadata() -> None:
    evaluator = PurposePolicyEvaluator()

    entity = _entity(
        EntityType.ADDRESS.value,
        page_number=3,
        confidence=0.87,
    )

    result = evaluator.evaluate(
        document_id=uuid4(),
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        entities=[entity],
        visual_regions=[],
    )

    decision = result.decisions[0]

    assert decision.subject_id == entity.id
    assert decision.page_number == 3
    assert decision.confidence == 0.87
    assert decision.subject_kind == PolicySubjectKind.ENTITY
    assert decision.subject_type == EntityType.ADDRESS.value
    assert decision.action == PolicyAction.RETAIN
    assert decision.rule_id == "proof_of_address.address.retain"


def test_visual_decision_preserves_safe_detection_metadata() -> None:
    evaluator = PurposePolicyEvaluator()

    region = _visual_region(
        VisualRegionType.SIGNATURE.value,
        page_number=2,
        confidence=0.81,
    )

    result = evaluator.evaluate(
        document_id=uuid4(),
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        entities=[],
        visual_regions=[region],
    )

    decision = result.decisions[0]

    assert decision.subject_id == region.id
    assert decision.page_number == 2
    assert decision.confidence == 0.81
    assert decision.subject_kind == PolicySubjectKind.VISUAL_REGION
    assert decision.subject_type == VisualRegionType.SIGNATURE.value
    assert decision.action == PolicyAction.REDACT


def test_unknown_entity_type_defaults_to_review() -> None:
    evaluator = PurposePolicyEvaluator()

    unknown = _entity(
        "future_sensitive_entity",
    )

    result = evaluator.evaluate(
        document_id=uuid4(),
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        entities=[unknown],
        visual_regions=[],
    )

    decision = result.decisions[0]

    assert decision.subject_type == "future_sensitive_entity"
    assert decision.action == PolicyAction.REVIEW
    assert decision.rule_id == "fallback.review"


def test_unknown_visual_type_defaults_to_review() -> None:
    evaluator = PurposePolicyEvaluator()

    unknown = _visual_region(
        "future_visual_region",
    )

    result = evaluator.evaluate(
        document_id=uuid4(),
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        entities=[],
        visual_regions=[unknown],
    )

    decision = result.decisions[0]

    assert decision.subject_type == "future_visual_region"
    assert decision.action == PolicyAction.REVIEW
    assert decision.rule_id == "fallback.review"


def test_evaluation_is_deterministic() -> None:
    evaluator = PurposePolicyEvaluator()
    document_id = uuid4()

    entity = _entity(
        EntityType.ACCOUNT_NUMBER.value,
    )

    first = evaluator.evaluate(
        document_id=document_id,
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        entities=[entity],
        visual_regions=[],
    )

    second = evaluator.evaluate(
        document_id=document_id,
        sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
        entities=[entity],
        visual_regions=[],
    )

    assert first == second