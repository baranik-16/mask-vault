"""Credential validation and password verification for local user accounts."""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets

USERNAME_PATTERN = re.compile(r"^[a-z][a-z0-9_.-]{2,31}$")
SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1


def normalized_username(value: str) -> str | None:
    """Use stable lowercase login names and reject ambiguous characters."""
    candidate = value.strip().lower()
    return candidate if USERNAME_PATTERN.fullmatch(candidate) else None


def password_is_acceptable(value: str) -> bool:
    """Reject short or excessively long passwords without modifying their content."""
    size = len(value.encode("utf-8"))
    return len(value) >= 12 and size <= 256


def hash_password(password: str) -> str:
    """Generate a salted, memory-hard scrypt password hash."""
    if not password_is_acceptable(password):
        raise ValueError("Password must contain at least 12 characters (max 256 bytes).")
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32
    )
    return f"scrypt_v1${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Compare credential hashes without exposing user-specific exceptions."""
    if len(password.encode("utf-8")) > 256:
        return False
    try:
        version, salt_hex, expected_hex = stored.split("$")
        if version != "scrypt_v1":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(expected_hex)
        if len(salt) != 16 or len(expected) != 32:
            return False
        actual = hashlib.scrypt(
            password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, MemoryError):
        return False
