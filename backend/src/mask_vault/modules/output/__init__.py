"""Controlled release of verified sanitized documents."""

from mask_vault.modules.output.service import SanitizedOutputService
from mask_vault.modules.output.types import SanitizedOutput

__all__ = [
    "SanitizedOutput",
    "SanitizedOutputService",
]
