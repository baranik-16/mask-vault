"""Contracts for releasing verified sanitized output."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SanitizedOutput:
    """Verified sanitized bytes safe for controlled release."""

    content: bytes
    media_type: str
    filename: str
    sha256_hex: str
