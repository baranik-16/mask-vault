"""Safe API contracts for document detection results."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DetectedEntityResponse(BaseModel):
    """Non-sensitive entity metadata suitable for operational inspection."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    page_number: int
    entity_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_x0: float = Field(ge=0.0, le=1.0)
    bbox_y0: float = Field(ge=0.0, le=1.0)
    bbox_x1: float = Field(ge=0.0, le=1.0)
    bbox_y1: float = Field(ge=0.0, le=1.0)
    detector_sources: list[str]


class DetectionRunResponse(BaseModel):
    """Latest structured PII detection summary without plaintext values."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    schema_version: str
    detector_version: str
    entity_count: int
    processing_duration_ms: int
    completed_at: datetime
    entities: list[DetectedEntityResponse]


class DetectedVisualRegionResponse(BaseModel):
    """Safe metadata describing a detected visual-sensitive region."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    page_number: int
    region_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_x0: float = Field(ge=0.0, le=1.0)
    bbox_y0: float = Field(ge=0.0, le=1.0)
    bbox_x1: float = Field(ge=0.0, le=1.0)
    bbox_y1: float = Field(ge=0.0, le=1.0)
    detector_source: str


class VisualDetectionRunResponse(BaseModel):
    """Latest visual detection summary without document image content."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    schema_version: str
    detector_version: str
    region_count: int
    processing_duration_ms: int
    completed_at: datetime
    regions: list[DetectedVisualRegionResponse]