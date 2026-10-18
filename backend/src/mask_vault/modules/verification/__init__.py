"""Independent sanitized-output verification."""

from mask_vault.modules.verification.service import SanitizedDocumentVerificationService
from mask_vault.modules.verification.types import (
    VerificationRegion,
    VerificationResult,
)
from mask_vault.modules.verification.verifier import (
    SanitizedDocumentVerificationError,
    SanitizedDocumentVerifier,
)

__all__ = [
    "SanitizedDocumentVerificationError",
    "SanitizedDocumentVerificationService",
    "SanitizedDocumentVerifier",
    "VerificationRegion",
    "VerificationResult",
]
