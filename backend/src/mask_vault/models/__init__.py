"""ORM model registry."""

from mask_vault.models.analysis import DocumentAnalysis
from mask_vault.models.artifact import ArtifactKind, DocumentArtifact
from mask_vault.models.base import Base
from mask_vault.models.detection import DetectedEntity, EntityDetectionRun
from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob

__all__ = [
    "ArtifactKind",
    "Base",
    "DetectedEntity",
    "Document",
    "DocumentAnalysis",
    "DocumentArtifact",
    "EntityDetectionRun",
    "ProcessingJob",
]
