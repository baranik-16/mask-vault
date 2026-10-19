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
        "No explicit purpose-specific rule exists for this detected type; human review is required."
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
            "An address may provide context but is not always necessary to verify income.",
        ),
        EntityType.LOCATION: PolicyRule(
            PolicyAction.REVIEW,
            "proof_of_income.location.review",
            "Location information may be contextual but is not always necessary to verify income.",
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
            "The student's name is required to associate the qualification with the individual.",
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


def _purpose_rule(
    purpose: SharingPurpose,
    entity_type: EntityType,
    action: PolicyAction,
    rationale: str,
) -> PolicyRule:
    return PolicyRule(
        action=action,
        rule_id=(f"{purpose.value}.{entity_type.value}.{action.value}"),
        rationale=rationale,
    )


_ID_DOCUMENT_IDENTIFIERS = (
    EntityType.AADHAAR_NUMBER,
    EntityType.PAN_NUMBER,
    EntityType.DRIVING_LICENCE_NUMBER,
    EntityType.PASSPORT_NUMBER,
)


# Existing use cases should never expose unrelated identity-document
# identifiers merely because those entities were added later.
for _existing_purpose in (
    SharingPurpose.PROOF_OF_ADDRESS,
    SharingPurpose.PROOF_OF_INCOME,
    SharingPurpose.ACADEMIC_VERIFICATION,
):
    for _entity_type in (
        *_ID_DOCUMENT_IDENTIFIERS,
        EntityType.DATE_OF_BIRTH,
    ):
        _ENTITY_RULES[_existing_purpose][_entity_type] = _purpose_rule(
            _existing_purpose,
            _entity_type,
            PolicyAction.REDACT,
            ("This identity attribute is not required for the selected disclosure purpose."),
        )


_ENTITY_RULES[SharingPurpose.IDENTITY_VERIFICATION] = {
    EntityType.PERSON_NAME: _purpose_rule(
        SharingPurpose.IDENTITY_VERIFICATION,
        EntityType.PERSON_NAME,
        PolicyAction.RETAIN,
        "The person's name is directly relevant to identity verification.",
    ),
    EntityType.DATE_OF_BIRTH: _purpose_rule(
        SharingPurpose.IDENTITY_VERIFICATION,
        EntityType.DATE_OF_BIRTH,
        PolicyAction.RETAIN,
        "Date of birth can be required to establish identity.",
    ),
    EntityType.ADDRESS: _purpose_rule(
        SharingPurpose.IDENTITY_VERIFICATION,
        EntityType.ADDRESS,
        PolicyAction.REVIEW,
        "Address necessity depends on the identity-verification transaction.",
    ),
    **{
        entity_type: _purpose_rule(
            SharingPurpose.IDENTITY_VERIFICATION,
            entity_type,
            PolicyAction.REVIEW,
            "The identifier may be required for identity verification but requires confirmation.",
        )
        for entity_type in _ID_DOCUMENT_IDENTIFIERS
    },
    EntityType.EMAIL_ADDRESS: _purpose_rule(
        SharingPurpose.IDENTITY_VERIFICATION,
        EntityType.EMAIL_ADDRESS,
        PolicyAction.REDACT,
        "Email is not normally required to prove identity.",
    ),
    EntityType.PHONE_NUMBER: _purpose_rule(
        SharingPurpose.IDENTITY_VERIFICATION,
        EntityType.PHONE_NUMBER,
        PolicyAction.REDACT,
        "Phone information is not normally required to prove identity.",
    ),
    EntityType.IBAN: _purpose_rule(
        SharingPurpose.IDENTITY_VERIFICATION,
        EntityType.IBAN,
        PolicyAction.REDACT,
        "Bank identifiers are unrelated to basic identity verification.",
    ),
    EntityType.SORT_CODE: _purpose_rule(
        SharingPurpose.IDENTITY_VERIFICATION,
        EntityType.SORT_CODE,
        PolicyAction.REDACT,
        "Bank routing details are unrelated to basic identity verification.",
    ),
    EntityType.ACCOUNT_NUMBER: _purpose_rule(
        SharingPurpose.IDENTITY_VERIFICATION,
        EntityType.ACCOUNT_NUMBER,
        PolicyAction.REDACT,
        "Bank account details are unrelated to basic identity verification.",
    ),
}


_ENTITY_RULES[SharingPurpose.KYC_VERIFICATION] = {
    EntityType.PERSON_NAME: _purpose_rule(
        SharingPurpose.KYC_VERIFICATION,
        EntityType.PERSON_NAME,
        PolicyAction.RETAIN,
        "Name is directly relevant to KYC verification.",
    ),
    EntityType.DATE_OF_BIRTH: _purpose_rule(
        SharingPurpose.KYC_VERIFICATION,
        EntityType.DATE_OF_BIRTH,
        PolicyAction.RETAIN,
        "Date of birth is commonly relevant to KYC verification.",
    ),
    EntityType.ADDRESS: _purpose_rule(
        SharingPurpose.KYC_VERIFICATION,
        EntityType.ADDRESS,
        PolicyAction.RETAIN,
        "Residential address can be relevant to KYC verification.",
    ),
    **{
        entity_type: _purpose_rule(
            SharingPurpose.KYC_VERIFICATION,
            entity_type,
            PolicyAction.REVIEW,
            "The identifier may be relevant to KYC but should be disclosed only after review.",
        )
        for entity_type in _ID_DOCUMENT_IDENTIFIERS
    },
    EntityType.EMAIL_ADDRESS: _purpose_rule(
        SharingPurpose.KYC_VERIFICATION,
        EntityType.EMAIL_ADDRESS,
        PolicyAction.REDACT,
        "Personal email disclosure is not automatically required for KYC.",
    ),
    EntityType.PHONE_NUMBER: _purpose_rule(
        SharingPurpose.KYC_VERIFICATION,
        EntityType.PHONE_NUMBER,
        PolicyAction.REDACT,
        "Personal phone disclosure is not automatically required for KYC.",
    ),
    EntityType.IBAN: _purpose_rule(
        SharingPurpose.KYC_VERIFICATION,
        EntityType.IBAN,
        PolicyAction.REVIEW,
        "Bank identifiers may be relevant in some KYC workflows.",
    ),
    EntityType.ACCOUNT_NUMBER: _purpose_rule(
        SharingPurpose.KYC_VERIFICATION,
        EntityType.ACCOUNT_NUMBER,
        PolicyAction.REVIEW,
        "An account number may be relevant in some KYC workflows.",
    ),
}


_ENTITY_RULES[SharingPurpose.AGE_VERIFICATION] = {
    EntityType.DATE_OF_BIRTH: _purpose_rule(
        SharingPurpose.AGE_VERIFICATION,
        EntityType.DATE_OF_BIRTH,
        PolicyAction.RETAIN,
        "Date of birth is directly relevant to age verification.",
    ),
    EntityType.PERSON_NAME: _purpose_rule(
        SharingPurpose.AGE_VERIFICATION,
        EntityType.PERSON_NAME,
        PolicyAction.REVIEW,
        "Name may be needed to associate age evidence with an individual.",
    ),
    **{
        entity_type: _purpose_rule(
            SharingPurpose.AGE_VERIFICATION,
            entity_type,
            PolicyAction.REDACT,
            "The full document identifier is not required merely to verify age.",
        )
        for entity_type in _ID_DOCUMENT_IDENTIFIERS
    },
    EntityType.ADDRESS: _purpose_rule(
        SharingPurpose.AGE_VERIFICATION,
        EntityType.ADDRESS,
        PolicyAction.REDACT,
        "Residential address is not required for age verification.",
    ),
    EntityType.EMAIL_ADDRESS: _purpose_rule(
        SharingPurpose.AGE_VERIFICATION,
        EntityType.EMAIL_ADDRESS,
        PolicyAction.REDACT,
        "Email is not required for age verification.",
    ),
    EntityType.PHONE_NUMBER: _purpose_rule(
        SharingPurpose.AGE_VERIFICATION,
        EntityType.PHONE_NUMBER,
        PolicyAction.REDACT,
        "Phone information is not required for age verification.",
    ),
}


_ENTITY_RULES[SharingPurpose.EMPLOYMENT_VERIFICATION] = {
    EntityType.PERSON_NAME: _purpose_rule(
        SharingPurpose.EMPLOYMENT_VERIFICATION,
        EntityType.PERSON_NAME,
        PolicyAction.RETAIN,
        "The person's name associates employment evidence with them.",
    ),
    EntityType.ORGANIZATION: _purpose_rule(
        SharingPurpose.EMPLOYMENT_VERIFICATION,
        EntityType.ORGANIZATION,
        PolicyAction.RETAIN,
        "Employer identity is relevant to employment verification.",
    ),
    EntityType.DATE_TIME: _purpose_rule(
        SharingPurpose.EMPLOYMENT_VERIFICATION,
        EntityType.DATE_TIME,
        PolicyAction.RETAIN,
        "Employment-related dates may be relevant to verification.",
    ),
    EntityType.DATE_OF_BIRTH: _purpose_rule(
        SharingPurpose.EMPLOYMENT_VERIFICATION,
        EntityType.DATE_OF_BIRTH,
        PolicyAction.REVIEW,
        "Date of birth may be useful for matching but is not always necessary.",
    ),
    **{
        entity_type: _purpose_rule(
            SharingPurpose.EMPLOYMENT_VERIFICATION,
            entity_type,
            PolicyAction.REDACT,
            (
                "Government identity-document numbers are not normally required "
                "for employment verification."
            ),
        )
        for entity_type in _ID_DOCUMENT_IDENTIFIERS
    },
    EntityType.ADDRESS: _purpose_rule(
        SharingPurpose.EMPLOYMENT_VERIFICATION,
        EntityType.ADDRESS,
        PolicyAction.REVIEW,
        "Address may provide context but requires necessity review.",
    ),
}


_ENTITY_RULES[SharingPurpose.LOAN_APPLICATION] = {
    EntityType.PERSON_NAME: _purpose_rule(
        SharingPurpose.LOAN_APPLICATION,
        EntityType.PERSON_NAME,
        PolicyAction.RETAIN,
        "Applicant name is directly relevant to a loan application.",
    ),
    EntityType.ADDRESS: _purpose_rule(
        SharingPurpose.LOAN_APPLICATION,
        EntityType.ADDRESS,
        PolicyAction.RETAIN,
        "Applicant address can be relevant to a loan application.",
    ),
    EntityType.DATE_OF_BIRTH: _purpose_rule(
        SharingPurpose.LOAN_APPLICATION,
        EntityType.DATE_OF_BIRTH,
        PolicyAction.REVIEW,
        "Date of birth may be relevant but should be confirmed before disclosure.",
    ),
    **{
        entity_type: _purpose_rule(
            SharingPurpose.LOAN_APPLICATION,
            entity_type,
            PolicyAction.REVIEW,
            (
                "Identity-document identifiers can be relevant to lending but "
                "require reviewer confirmation."
            ),
        )
        for entity_type in _ID_DOCUMENT_IDENTIFIERS
    },
    EntityType.EMAIL_ADDRESS: _purpose_rule(
        SharingPurpose.LOAN_APPLICATION,
        EntityType.EMAIL_ADDRESS,
        PolicyAction.REVIEW,
        "Contact information may be required by the lender.",
    ),
    EntityType.PHONE_NUMBER: _purpose_rule(
        SharingPurpose.LOAN_APPLICATION,
        EntityType.PHONE_NUMBER,
        PolicyAction.REVIEW,
        "Contact information may be required by the lender.",
    ),
    EntityType.IBAN: _purpose_rule(
        SharingPurpose.LOAN_APPLICATION,
        EntityType.IBAN,
        PolicyAction.REVIEW,
        "Bank information may be relevant but requires confirmation.",
    ),
    EntityType.SORT_CODE: _purpose_rule(
        SharingPurpose.LOAN_APPLICATION,
        EntityType.SORT_CODE,
        PolicyAction.REVIEW,
        "Bank routing information may be relevant but requires confirmation.",
    ),
    EntityType.ACCOUNT_NUMBER: _purpose_rule(
        SharingPurpose.LOAN_APPLICATION,
        EntityType.ACCOUNT_NUMBER,
        PolicyAction.REVIEW,
        "Bank account information may be relevant but requires confirmation.",
    ),
}


# Names of parents, guardians or spouses are not automatically
# necessary for any supported disclosure purpose. A reviewer can
# still override the recommendation explicitly when a transaction
# genuinely requires that relationship.
for _purpose in SharingPurpose:
    _ENTITY_RULES.setdefault(
        _purpose,
        {},
    )[EntityType.SECONDARY_PERSON_NAME] = PolicyRule(
        action=PolicyAction.REDACT,
        rule_id="secondary_person_name.default.redact",
        rationale=(
            "A related person's name is not automatically required "
            "for the selected sharing purpose."
        ),
    )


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


_VISUAL_RULES.update(
    {
        SharingPurpose.IDENTITY_VERIFICATION: {
            VisualRegionType.QR_CODE: PolicyRule(
                PolicyAction.REVIEW,
                "identity_verification.qr_code.review",
                "The QR code may contain identity or verification data.",
            ),
            VisualRegionType.PHOTOGRAPH: PolicyRule(
                PolicyAction.REVIEW,
                "identity_verification.photograph.review",
                "The photograph may be relevant to identity verification.",
            ),
            VisualRegionType.SIGNATURE: PolicyRule(
                PolicyAction.REDACT,
                "identity_verification.signature.redact",
                "A signature is not automatically required for basic identity verification.",
            ),
        },
        SharingPurpose.KYC_VERIFICATION: {
            VisualRegionType.QR_CODE: PolicyRule(
                PolicyAction.REVIEW,
                "kyc_verification.qr_code.review",
                "The QR code may contain KYC-relevant verification data.",
            ),
            VisualRegionType.PHOTOGRAPH: PolicyRule(
                PolicyAction.REVIEW,
                "kyc_verification.photograph.review",
                "Photograph necessity depends on the KYC workflow.",
            ),
            VisualRegionType.SIGNATURE: PolicyRule(
                PolicyAction.REVIEW,
                "kyc_verification.signature.review",
                "Signature necessity depends on the KYC workflow.",
            ),
        },
        SharingPurpose.AGE_VERIFICATION: {
            VisualRegionType.QR_CODE: PolicyRule(
                PolicyAction.REDACT,
                "age_verification.qr_code.redact",
                "Encoded QR content is not required merely to establish age.",
            ),
            VisualRegionType.PHOTOGRAPH: PolicyRule(
                PolicyAction.REVIEW,
                "age_verification.photograph.review",
                "A photograph may help associate age evidence with the individual.",
            ),
            VisualRegionType.SIGNATURE: PolicyRule(
                PolicyAction.REDACT,
                "age_verification.signature.redact",
                "A signature is not required to establish age.",
            ),
        },
        SharingPurpose.EMPLOYMENT_VERIFICATION: {
            VisualRegionType.QR_CODE: PolicyRule(
                PolicyAction.REVIEW,
                "employment_verification.qr_code.review",
                "A QR code may provide document-authentication evidence.",
            ),
            VisualRegionType.PHOTOGRAPH: PolicyRule(
                PolicyAction.REDACT,
                "employment_verification.photograph.redact",
                "A personal photograph is not normally required to verify employment.",
            ),
            VisualRegionType.SIGNATURE: PolicyRule(
                PolicyAction.REVIEW,
                "employment_verification.signature.review",
                "An issuer signature may contribute to document authenticity.",
            ),
        },
        SharingPurpose.LOAN_APPLICATION: {
            VisualRegionType.QR_CODE: PolicyRule(
                PolicyAction.REVIEW,
                "loan_application.qr_code.review",
                "QR content may be relevant but requires reviewer confirmation.",
            ),
            VisualRegionType.PHOTOGRAPH: PolicyRule(
                PolicyAction.REDACT,
                "loan_application.photograph.redact",
                "A photograph should not be disclosed automatically for lending.",
            ),
            VisualRegionType.SIGNATURE: PolicyRule(
                PolicyAction.REVIEW,
                "loan_application.signature.review",
                "Signature disclosure requires reviewer confirmation.",
            ),
        },
    }
)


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
