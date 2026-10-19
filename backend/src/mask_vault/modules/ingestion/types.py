"""Domain enums for document ingestion and processing lifecycle state."""

from enum import StrEnum


class DocumentType(StrEnum):
    BANK_STATEMENT = "bank_statement"
    PAYSLIP = "payslip"
    ACADEMIC_CERTIFICATE = "academic_certificate"
    AADHAAR_CARD = "aadhaar_card"
    PAN_CARD = "pan_card"
    DRIVING_LICENCE = "driving_licence"
    PASSPORT = "passport"
    UTILITY_BILL = "utility_bill"


class SharingPurpose(StrEnum):
    PROOF_OF_ADDRESS = "proof_of_address"
    PROOF_OF_INCOME = "proof_of_income"
    ACADEMIC_VERIFICATION = "academic_verification"
    IDENTITY_VERIFICATION = "identity_verification"
    KYC_VERIFICATION = "kyc_verification"
    AGE_VERIFICATION = "age_verification"
    EMPLOYMENT_VERIFICATION = "employment_verification"
    LOAN_APPLICATION = "loan_application"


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
