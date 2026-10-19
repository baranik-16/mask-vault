"""Tests for the supported document taxonomy."""

from mask_vault.modules.document_intelligence.pii.types import EntityType
from mask_vault.modules.ingestion.types import (
    DocumentType,
    SharingPurpose,
)
from mask_vault.modules.policy.rules import (
    get_entity_rule,
)
from mask_vault.modules.policy.types import (
    PolicyAction,
)


def test_supported_document_types() -> None:
    assert {
        item.value
        for item in DocumentType
    } == {
        "bank_statement",
        "payslip",
        "academic_certificate",
        "aadhaar_card",
        "pan_card",
        "driving_licence",
        "passport",
        "utility_bill",
    }


def test_supported_sharing_purposes() -> None:
    assert {
        item.value
        for item in SharingPurpose
    } == {
        "proof_of_address",
        "proof_of_income",
        "academic_verification",
        "identity_verification",
        "kyc_verification",
        "age_verification",
        "employment_verification",
        "loan_application",
    }


def test_new_purposes_fail_safe_before_specific_rules() -> None:
    purposes = (
        SharingPurpose.IDENTITY_VERIFICATION,
        SharingPurpose.KYC_VERIFICATION,
        SharingPurpose.AGE_VERIFICATION,
        SharingPurpose.EMPLOYMENT_VERIFICATION,
        SharingPurpose.LOAN_APPLICATION,
    )

    for purpose in purposes:
        rule = get_entity_rule(
            purpose,
            EntityType.PERSON_NAME,
        )

        assert rule.action == PolicyAction.REVIEW
        assert rule.rule_id == "fallback.review"
