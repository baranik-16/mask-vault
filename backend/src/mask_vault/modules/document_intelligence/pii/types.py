"""PII detection contracts used by the document-intelligence pipeline."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from mask_vault.modules.document_intelligence.extraction.types import NormalizedBoundingBox


class EntityType(StrEnum):
    """Sensitive entity classes supported by document intelligence."""

    EMAIL_ADDRESS = "email_address"
    PHONE_NUMBER = "phone_number"
    IBAN = "iban"
    SORT_CODE = "sort_code"
    ACCOUNT_NUMBER = "account_number"
    CUSTOMER_ID = "customer_id"
    PAYMENT_REFERENCE = "payment_reference"
    DATE_TIME = "date_time"

    PERSON_NAME = "person_name"
    ORGANIZATION = "organization"
    LOCATION = "location"
    ADDRESS = "address"


class DetectorSource(StrEnum):
    """Detector implementations contributing evidence to an entity."""

    STRUCTURED_PATTERN = "structured_pattern"
    PRESIDIO = "presidio"
    CONTEXTUAL_NER = "contextual_ner"
    CONTEXTUAL_ADDRESS = "contextual_address"


class DetectionCandidate(BaseModel):
    """In-memory detection retaining plaintext only inside protected processing."""

    entity_type: EntityType
    page_number: int = Field(ge=1)
    text: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    bbox: NormalizedBoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    sources: list[DetectorSource] = Field(min_length=1)


class DetectionManifest(BaseModel):
    """Encrypted entity manifest containing sensitive detection evidence."""

    schema_version: str = "1.0"
    document_id: UUID
    run_id: UUID
    entities: list[DetectionCandidate]
