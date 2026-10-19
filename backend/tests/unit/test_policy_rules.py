"""Tests for deterministic purpose-aware privacy rules."""

import pytest

from mask_vault.modules.document_intelligence.pii.types import EntityType
from mask_vault.modules.document_intelligence.vision.types import VisualRegionType
from mask_vault.modules.ingestion.types import SharingPurpose
from mask_vault.modules.policy.rules import (
    get_entity_rule,
    get_visual_rule,
)
from mask_vault.modules.policy.types import PolicyAction


@pytest.mark.parametrize(
    ("purpose", "entity_type", "expected_action"),
    [
        (
            SharingPurpose.PROOF_OF_ADDRESS,
            EntityType.PERSON_NAME,
            PolicyAction.RETAIN,
        ),
        (
            SharingPurpose.PROOF_OF_ADDRESS,
            EntityType.ADDRESS,
            PolicyAction.RETAIN,
        ),
        (
            SharingPurpose.PROOF_OF_ADDRESS,
            EntityType.ACCOUNT_NUMBER,
            PolicyAction.REDACT,
        ),
        (
            SharingPurpose.PROOF_OF_INCOME,
            EntityType.ORGANIZATION,
            PolicyAction.RETAIN,
        ),
        (
            SharingPurpose.PROOF_OF_INCOME,
            EntityType.ADDRESS,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.PROOF_OF_INCOME,
            EntityType.IBAN,
            PolicyAction.REDACT,
        ),
        (
            SharingPurpose.ACADEMIC_VERIFICATION,
            EntityType.PERSON_NAME,
            PolicyAction.RETAIN,
        ),
        (
            SharingPurpose.ACADEMIC_VERIFICATION,
            EntityType.ADDRESS,
            PolicyAction.REDACT,
        ),
        (
            SharingPurpose.ACADEMIC_VERIFICATION,
            EntityType.LOCATION,
            PolicyAction.REVIEW,
        ),
    ],
)
def test_entity_rules_return_expected_actions(
    purpose: SharingPurpose,
    entity_type: EntityType,
    expected_action: PolicyAction,
) -> None:
    rule = get_entity_rule(
        purpose,
        entity_type,
    )

    assert rule.action == expected_action
    assert rule.rule_id
    assert rule.rationale


@pytest.mark.parametrize(
    ("purpose", "region_type", "expected_action"),
    [
        (
            SharingPurpose.PROOF_OF_ADDRESS,
            VisualRegionType.QR_CODE,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.PROOF_OF_ADDRESS,
            VisualRegionType.PHOTOGRAPH,
            PolicyAction.REDACT,
        ),
        (
            SharingPurpose.PROOF_OF_ADDRESS,
            VisualRegionType.SIGNATURE,
            PolicyAction.REDACT,
        ),
        (
            SharingPurpose.PROOF_OF_INCOME,
            VisualRegionType.QR_CODE,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.PROOF_OF_INCOME,
            VisualRegionType.PHOTOGRAPH,
            PolicyAction.REDACT,
        ),
        (
            SharingPurpose.PROOF_OF_INCOME,
            VisualRegionType.SIGNATURE,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.ACADEMIC_VERIFICATION,
            VisualRegionType.QR_CODE,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.ACADEMIC_VERIFICATION,
            VisualRegionType.PHOTOGRAPH,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.ACADEMIC_VERIFICATION,
            VisualRegionType.SIGNATURE,
            PolicyAction.REVIEW,
        ),
    ],
)
def test_visual_rules_return_expected_actions(
    purpose: SharingPurpose,
    region_type: VisualRegionType,
    expected_action: PolicyAction,
) -> None:
    rule = get_visual_rule(
        purpose,
        region_type,
    )

    assert rule.action == expected_action
    assert rule.rule_id
    assert rule.rationale


def test_unmapped_entity_defaults_to_review() -> None:
    rule = get_entity_rule(
        SharingPurpose.PROOF_OF_ADDRESS,
        EntityType.ORGANIZATION,
    )

    assert rule.action == PolicyAction.REVIEW
    assert rule.rule_id == "fallback.review"


def test_rules_are_deterministic() -> None:
    first = get_entity_rule(
        SharingPurpose.PROOF_OF_ADDRESS,
        EntityType.ACCOUNT_NUMBER,
    )

    second = get_entity_rule(
        SharingPurpose.PROOF_OF_ADDRESS,
        EntityType.ACCOUNT_NUMBER,
    )

    assert first == second


@pytest.mark.parametrize(
    ("purpose", "entity_type", "expected_action"),
    [
        (
            SharingPurpose.IDENTITY_VERIFICATION,
            EntityType.PERSON_NAME,
            PolicyAction.RETAIN,
        ),
        (
            SharingPurpose.IDENTITY_VERIFICATION,
            EntityType.AADHAAR_NUMBER,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.KYC_VERIFICATION,
            EntityType.PAN_NUMBER,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.AGE_VERIFICATION,
            EntityType.DATE_OF_BIRTH,
            PolicyAction.RETAIN,
        ),
        (
            SharingPurpose.AGE_VERIFICATION,
            EntityType.AADHAAR_NUMBER,
            PolicyAction.REDACT,
        ),
        (
            SharingPurpose.EMPLOYMENT_VERIFICATION,
            EntityType.PASSPORT_NUMBER,
            PolicyAction.REDACT,
        ),
        (
            SharingPurpose.LOAN_APPLICATION,
            EntityType.PAN_NUMBER,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.PROOF_OF_ADDRESS,
            EntityType.PAN_NUMBER,
            PolicyAction.REDACT,
        ),
    ],
)
def test_identity_document_policy_rules(
    purpose: SharingPurpose,
    entity_type: EntityType,
    expected_action: PolicyAction,
) -> None:
    rule = get_entity_rule(
        purpose,
        entity_type,
    )

    assert rule.action == expected_action
    assert rule.rule_id != "fallback.review"


@pytest.mark.parametrize(
    ("purpose", "region_type", "expected_action"),
    [
        (
            SharingPurpose.IDENTITY_VERIFICATION,
            VisualRegionType.PHOTOGRAPH,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.KYC_VERIFICATION,
            VisualRegionType.QR_CODE,
            PolicyAction.REVIEW,
        ),
        (
            SharingPurpose.AGE_VERIFICATION,
            VisualRegionType.SIGNATURE,
            PolicyAction.REDACT,
        ),
        (
            SharingPurpose.EMPLOYMENT_VERIFICATION,
            VisualRegionType.PHOTOGRAPH,
            PolicyAction.REDACT,
        ),
        (
            SharingPurpose.LOAN_APPLICATION,
            VisualRegionType.SIGNATURE,
            PolicyAction.REVIEW,
        ),
    ],
)
def test_identity_document_visual_rules(
    purpose: SharingPurpose,
    region_type: VisualRegionType,
    expected_action: PolicyAction,
) -> None:
    rule = get_visual_rule(
        purpose,
        region_type,
    )

    assert rule.action == expected_action
