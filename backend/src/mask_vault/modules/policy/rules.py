"""Deterministic purpose-aware privacy rules."""

from __future__ import annotations

from dataclasses import dataclass

from mask_vault.modules.document_intelligence.pii.types import EntityType
from mask_vault.modules.document_intelligence.vision.types import VisualRegionType
from mask_vault.modules.ingestion.types import SharingPurpose
from mask_vault.modules.policy.types import PolicyAction


@dataclass(frozen=True)
class PolicyRule:
    """One deterministic privacy rule."""

    action: PolicyAction
    rule_id: str
    rationale: str


_REVIEW_FALLBACK = PolicyRule(
    action=PolicyAction.REVIEW,
    rule_id="fallback.review",
    rationale=(
        "No explicit purpose-specific rule exists for this detected type; "
        "human review is required."
    ),
)


_ENTITY_RULES: dict[
    SharingPurpose,
    dict[EntityType, PolicyRule],
] = {
    SharingPurpose.PROOF_OF_ADDRESS: {
        EntityType.PERSON_NAME: PolicyRule(
            PolicyAction.RETAIN,
            "proof_of_address.person_name.retain",
            "A person's name is normally required to associate the document "
            "with the individual providing proof of address.",
        ),
        EntityType.ADDRESS: PolicyRule(
            PolicyAction.RETAIN,
            "proof_of_address.address.retain",
            "The address is required for the stated proof-of-address purpose.",
        ),
        EntityType.DATE_TIME: PolicyRule(
            PolicyAction.RETAIN,
            "proof_of_address.date_time.retain",
            "Document dates can establish whether proof of address is current.",
        ),
        EntityType.EMAIL_ADDRESS: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_address.email.redact",
            "An email address is not required to establish residential address.",
        ),
        EntityType.PHONE_NUMBER: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_address.phone.redact",
            "A phone number is not required to establish residential address.",
        ),
        EntityType.IBAN: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_address.iban.redact",
            "Bank account identifiers are not required for proof of address.",
        ),
        EntityType.SORT_CODE: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_address.sort_code.redact",
            "Bank routing information is not required for proof of address.",
        ),
        EntityType.ACCOUNT_NUMBER: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_address.account_number.redact",
            "An account number is not required for proof of address.",
        ),
        EntityType.CUSTOMER_ID: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_address.customer_id.redact",
            "A customer identifier is not required for proof of address.",
        ),
        EntityType.PAYMENT_REFERENCE: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_address.payment_reference.redact",
            "Payment references are not required for proof of address.",
        ),
    },
    SharingPurpose.PROOF_OF_INCOME: {
        EntityType.PERSON_NAME: PolicyRule(
            PolicyAction.RETAIN,
            "proof_of_income.person_name.retain",
            "The individual's name associates the income evidence with them.",
        ),
        EntityType.ORGANIZATION: PolicyRule(
            PolicyAction.RETAIN,
            "proof_of_income.organization.retain",
            "Employer or paying-organization identity is relevant to income evidence.",
        ),
        EntityType.DATE_TIME: PolicyRule(
            PolicyAction.RETAIN,
            "proof_of_income.date_time.retain",
            "Pay-period and document dates are relevant to income evidence.",
        ),
        EntityType.ADDRESS: PolicyRule(
            PolicyAction.REVIEW,
            "proof_of_income.address.review",
            "An address may provide context but is not always necessary "
            "to verify income.",
        ),
        EntityType.LOCATION: PolicyRule(
            PolicyAction.REVIEW,
            "proof_of_income.location.review",
            "Location information may be contextual but is not always "
            "necessary to verify income.",
        ),
        EntityType.EMAIL_ADDRESS: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_income.email.redact",
            "Personal email information is not normally required to verify income.",
        ),
        EntityType.PHONE_NUMBER: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_income.phone.redact",
            "Phone information is not normally required to verify income.",
        ),
        EntityType.IBAN: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_income.iban.redact",
            "Full bank account identifiers are not required to establish income.",
        ),
        EntityType.SORT_CODE: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_income.sort_code.redact",
            "Bank routing information is not required to establish income.",
        ),
        EntityType.ACCOUNT_NUMBER: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_income.account_number.redact",
            "An account number is not required to establish income.",
        ),
        EntityType.CUSTOMER_ID: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_income.customer_id.redact",
            "A customer identifier is not required to establish income.",
        ),
        EntityType.PAYMENT_REFERENCE: PolicyRule(
            PolicyAction.REVIEW,
            "proof_of_income.payment_reference.review",
            "A payment reference may occasionally help establish income source "
            "but requires contextual review.",
        ),
    },
    SharingPurpose.ACADEMIC_VERIFICATION: {
        EntityType.PERSON_NAME: PolicyRule(
            PolicyAction.RETAIN,
            "academic_verification.person_name.retain",
            "The student's name is required to associate the qualification "
            "with the individual.",
        ),
        EntityType.ORGANIZATION: PolicyRule(
            PolicyAction.RETAIN,
            "academic_verification.organization.retain",
            "The issuing academic institution is relevant to qualification verification.",
        ),
        EntityType.DATE_TIME: PolicyRule(
            PolicyAction.RETAIN,
            "academic_verification.date_time.retain",
            "Award and completion dates are relevant to academic verification.",
        ),
        EntityType.LOCATION: PolicyRule(
            PolicyAction.REVIEW,
            "academic_verification.location.review",
            "Institutional location may provide context but is not always necessary.",
        ),
        EntityType.ADDRESS: PolicyRule(
            PolicyAction.REDACT,
            "academic_verification.address.redact",
            "A residential address is not normally required to verify a qualification.",
        ),
        EntityType.EMAIL_ADDRESS: PolicyRule(
            PolicyAction.REDACT,
            "academic_verification.email.redact",
            "Personal email information is not required to verify a qualification.",
        ),
        EntityType.PHONE_NUMBER: PolicyRule(
            PolicyAction.REDACT,
            "academic_verification.phone.redact",
            "Phone information is not required to verify a qualification.",
        ),
        EntityType.IBAN: PolicyRule(
            PolicyAction.REDACT,
            "academic_verification.iban.redact",
            "Bank account information is unrelated to academic verification.",
        ),
        EntityType.SORT_CODE: PolicyRule(
            PolicyAction.REDACT,
            "academic_verification.sort_code.redact",
            "Bank routing information is unrelated to academic verification.",
        ),
        EntityType.ACCOUNT_NUMBER: PolicyRule(
            PolicyAction.REDACT,
            "academic_verification.account_number.redact",
            "Bank account information is unrelated to academic verification.",
        ),
        EntityType.CUSTOMER_ID: PolicyRule(
            PolicyAction.REDACT,
            "academic_verification.customer_id.redact",
            "Unrelated customer identifiers are not necessary for academic verification.",
        ),
        EntityType.PAYMENT_REFERENCE: PolicyRule(
            PolicyAction.REDACT,
            "academic_verification.payment_reference.redact",
            "Payment references are unrelated to academic verification.",
        ),
    },
}


_VISUAL_RULES: dict[
    SharingPurpose,
    dict[VisualRegionType, PolicyRule],
] = {
    SharingPurpose.PROOF_OF_ADDRESS: {
        VisualRegionType.QR_CODE: PolicyRule(
            PolicyAction.REVIEW,
            "proof_of_address.qr_code.review",
            "QR codes may encode identifiers or verification information and "
            "require review before disclosure.",
        ),
        VisualRegionType.PHOTOGRAPH: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_address.photograph.redact",
            "A photograph is not normally required to establish residential address.",
        ),
        VisualRegionType.SIGNATURE: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_address.signature.redact",
            "A handwritten signature is not normally required for proof of address.",
        ),
    },
    SharingPurpose.PROOF_OF_INCOME: {
        VisualRegionType.QR_CODE: PolicyRule(
            PolicyAction.REVIEW,
            "proof_of_income.qr_code.review",
            "A QR code may contain payroll verification data or unrelated identifiers.",
        ),
        VisualRegionType.PHOTOGRAPH: PolicyRule(
            PolicyAction.REDACT,
            "proof_of_income.photograph.redact",
            "A photograph is not normally necessary to verify income.",
        ),
        VisualRegionType.SIGNATURE: PolicyRule(
            PolicyAction.REVIEW,
            "proof_of_income.signature.review",
            "A signature may occasionally form part of authenticating an income document.",
        ),
    },
    SharingPurpose.ACADEMIC_VERIFICATION: {
        VisualRegionType.QR_CODE: PolicyRule(
            PolicyAction.REVIEW,
            "academic_verification.qr_code.review",
            "A QR code may support certificate verification but its contents "
            "must be reviewed before disclosure.",
        ),
        VisualRegionType.PHOTOGRAPH: PolicyRule(
            PolicyAction.REVIEW,
            "academic_verification.photograph.review",
            "A photograph may be relevant on some academic identity documents "
            "but is not universally necessary.",
        ),
        VisualRegionType.SIGNATURE: PolicyRule(
            PolicyAction.REVIEW,
            "academic_verification.signature.review",
            "An issuer signature may contribute to document authenticity but "
            "requires human review.",
        ),
    },
}


def get_entity_rule(
    sharing_purpose: SharingPurpose,
    entity_type: EntityType,
) -> PolicyRule:
    """Return the purpose-specific rule for a detected entity."""

    return _ENTITY_RULES.get(
        sharing_purpose,
        {},
    ).get(
        entity_type,
        _REVIEW_FALLBACK,
    )


def get_visual_rule(
    sharing_purpose: SharingPurpose,
    region_type: VisualRegionType,
) -> PolicyRule:
    """Return the purpose-specific rule for a detected visual region."""

    return _VISUAL_RULES.get(
        sharing_purpose,
        {},
    ).get(
        region_type,
        _REVIEW_FALLBACK,
    )