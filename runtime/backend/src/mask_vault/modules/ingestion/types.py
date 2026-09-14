"""Domain enums for document ingestion and processing lifecycle state."""

from enum import StrEnum


class DocumentType(StrEnum):
    BANK_STATEMENT = "bank_statement"
    PAYSLIP = "payslip"
    ACADEMIC_CERTIFICATE = "academic_certificate"


class SharingPurpose(StrEnum):
    PROOF_OF_ADDRESS = "proof_of_address"
    PROOF_OF_INCOME = "proof_of_income"
    ACADEMIC_VERIFICATION = "academic_verification"


class DocumentStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    FAILED = "failed"
    DELETED = "deleted"


class ProcessingJobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProcessingStage(StrEnum):
    PREPROCESSING = "preprocessing"
    EXTRACTION = "extraction"
    OCR = "ocr"
    DETECTION = "detection"
    POLICY_EVALUATION = "policy_evaluation"
    HUMAN_REVIEW = "human_review"
    REDACTION = "redaction"
    VERIFICATION = "verification"
    COMPLETE = "complete"
