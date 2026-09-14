"""Coordinate-aware document layout contracts."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
    TextGranularity,
    TextSource,
)


class LayoutRelationType(StrEnum):
    """Supported deterministic spatial relationships."""

    LABEL_VALUE = "label_value"


class LayoutSpatialFeatures(BaseModel):
    """Geometry derived from a normalized page-relative bounding box."""

    width: float = Field(ge=0.0, le=1.0)
    height: float = Field(ge=0.0, le=1.0)
    center_x: float = Field(ge=0.0, le=1.0)
    center_y: float = Field(ge=0.0, le=1.0)
    area: float = Field(ge=0.0, le=1.0)
    aspect_ratio: float = Field(ge=0.0)


class LayoutToken(BaseModel):
    """One spatially ordered text region in the layout representation."""

    token_index: int = Field(ge=0)
    source_span_index: int = Field(ge=0)
    reading_order: int = Field(ge=0)
    line_index: int = Field(ge=0)

    text: str
    bbox: NormalizedBoundingBox
    spatial: LayoutSpatialFeatures

    confidence: float = Field(ge=0.0, le=1.0)
    source: TextSource
    granularity: TextGranularity


class LayoutLine(BaseModel):
    """A visually grouped horizontal line of layout tokens."""

    line_index: int = Field(ge=0)
    text: str
    bbox: NormalizedBoundingBox

    token_indices: list[int] = Field(
        min_length=1,
    )

    reading_order_start: int = Field(
        ge=0,
    )

    reading_order_end: int = Field(
        ge=0,
    )


class LayoutRelation(BaseModel):
    """Spatial relationship between a document label and its value."""

    relation_index: int = Field(ge=0)
    relation_type: LayoutRelationType

    label_line_index: int = Field(ge=0)

    value_line_indices: list[int] = Field(
        min_length=1,
    )

    label_token_indices: list[int] = Field(
        min_length=1,
    )

    value_token_indices: list[int] = Field(
        min_length=1,
    )

    label_text: str
    value_text: str

    label_bbox: NormalizedBoundingBox
    value_bbox: NormalizedBoundingBox

    evidence_score: float = Field(
        ge=0.0,
        le=1.0,
    )


class LayoutPage(BaseModel):
    """Deterministic spatial representation of one document page."""

    page_number: int = Field(ge=1)

    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)

    tokens: list[LayoutToken] = Field(
        default_factory=list,
    )

    lines: list[LayoutLine] = Field(
        default_factory=list,
    )

    relations: list[LayoutRelation] = Field(
        default_factory=list,
    )


class LayoutManifest(BaseModel):
    """Layout representation derived from an extraction manifest."""

    schema_version: str = "1.0"

    document_id: UUID

    pages: list[LayoutPage] = Field(
        default_factory=list,
    )
