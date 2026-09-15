"""Visual sensitive-content detection contracts."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, Field

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)


class VisualRegionType(StrEnum):
    """Visual region categories detected in document pages."""

    QR_CODE = "qr_code"
    PHOTOGRAPH = "photograph"
    SIGNATURE = "signature"


class VisualDetectorSource(StrEnum):
    """Detector implementations contributing visual evidence."""

    OPENCV_QR = "opencv_qr"
    OPENCV_FACE = "opencv_face"
    OPENCV_SIGNATURE = "opencv_signature"
    LOCAL_OBJECT_MODEL = "local_object_model"


class VisualDetectionCandidate(BaseModel):
    """One coordinate-aware visual sensitive-content candidate."""

    region_type: VisualRegionType
    page_number: int = Field(ge=1)

    bbox: NormalizedBoundingBox

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    source: VisualDetectorSource


class VisualDetectionManifest(BaseModel):
    """Protected visual-detection output for a document."""

    schema_version: str = "1.0"

    document_id: UUID
    run_id: UUID

    detections: list[VisualDetectionCandidate] = Field(
        default_factory=list,
    )