"""Permanent document sanitization primitives."""

from mask_vault.modules.redaction.engine import PermanentRedactionEngine
from mask_vault.modules.redaction.service import PermanentRedactionService
from mask_vault.modules.redaction.types import RedactionRegion, SanitizedDocument

__all__ = [
    "PermanentRedactionEngine",
    "PermanentRedactionService",
    "RedactionRegion",
    "SanitizedDocument",
]
