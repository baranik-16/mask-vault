"""Shared entity-detection contracts."""

from __future__ import annotations

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)


class EntityType(StrEnum):
    """Sensitive and contextual entity categories understood by Mask-Vault."""

    EMAIL_ADDRESS = "email_address"
    PHONE_NUMBER = "phone_number"
    IBAN = "iban"
    SORT_CODE = "sort_code"
    ACCOUNT_NUMBER = "account_number"
    CUSTOMER_ID = "customer_id"
    PAYMENT_REFERENCE = "payment_reference"
    DATE_TIME = "date_time"
    DATE_OF_BIRTH = "date_of_birth"

    AADHAAR_NUMBER = "aadhaar_number"
    PAN_NUMBER = "pan_number"
    DRIVING_LICENCE_NUMBER = "driving_licence_number"
    PASSPORT_NUMBER = "passport_number"

    PERSON_NAME = "person_name"
    SECONDARY_PERSON_NAME = "secondary_person_name"
    ORGANIZATION = "organization"
    LOCATION = "location"
    ADDRESS = "address"


class DetectorSource(StrEnum):
    """Detector implementations contributing evidence to an entity."""

    STRUCTURED_PATTERN = "structured_pattern"
    PRESIDIO = "presidio"
    LAYOUT_MODEL = "layout_model"
    CONTEXTUAL_NER = "contextual_ner"
    CUSTOM_CONTEXTUAL_MODEL = "custom_contextual_model"
    CONTEXTUAL_ADDRESS = "contextual_address"
    LAYOUT_RELATION = "layout_relation"
    DOCUMENT_SEMANTIC = "document_semantic"


class DetectionCandidate(BaseModel):
    """One coordinate-aware entity candidate produced by a detector."""

    entity_type: EntityType
    page_number: int = Field(ge=1)

    text: str

    start: int = Field(ge=0)
    end: int = Field(ge=0)

    bbox: NormalizedBoundingBox

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    sources: list[DetectorSource] = Field(
        min_length=1,
    )


class DetectionManifest(BaseModel):
    """Protected entity-detection output stored as an encrypted artifact."""

    schema_version: str = "1.0"

    document_id: UUID
    run_id: UUID

    entities: list[DetectionCandidate] = Field(
        default_factory=list,
    )
