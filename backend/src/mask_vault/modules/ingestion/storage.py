"""Encrypted local document storage abstraction."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path, PurePosixPath
from typing import Protocol
from uuid import uuid4

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from mask_vault.core.exceptions import AppError

_HEADER = b"MVLT1"
_NONCE_BYTES = 12


class StorageError(AppError):
    """Non-sensitive error surfaced when protected storage cannot complete an operation."""

    def __init__(self, *, code: str, message: str, status_code: int = 500) -> None:
        super().__init__(code=code, message=message, status_code=status_code)


class StorageIntegrityError(StorageError):
    """Raised when encrypted bytes fail AES-GCM authentication."""

    def __init__(self) -> None:
        super().__init__(
            code="storage_integrity_failure",
            message="Protected document storage failed its integrity check.",
        )


class DocumentStorage(Protocol):
    """Storage contract used by domain services rather than a concrete filesystem."""

    async def put(self, content: bytes) -> str: ...

    async def read(self, storage_key: str) -> bytes: ...

    async def delete(self, storage_key: str) -> None: ...

    async def exists(self, storage_key: str) -> bool: ...


class LocalEncryptedStorage:
    """AES-256-GCM encrypted local object storage.

    The uploaded plaintext remains in bounded process memory during ingestion and
    is never written to the local runtime directory. Each object receives a fresh
    random nonce and an application-generated opaque filename.
    """

    def __init__(self, root: Path, encryption_key: bytes) -> None:
        if len(encryption_key) != 32:
            raise ValueError("AES-256-GCM requires a 32-byte key")
        self._root = root.resolve()
        self._objects = self._root / "objects"
        self._aesgcm = AESGCM(encryption_key)

    async def put(self, content: bytes) -> str:
        return await asyncio.to_thread(self._put_sync, content)

    async def read(self, storage_key: str) -> bytes:
        return await asyncio.to_thread(self._read_sync, storage_key)

    async def delete(self, storage_key: str) -> None:
        await asyncio.to_thread(self._delete_sync, storage_key)

    async def exists(self, storage_key: str) -> bool:
        return await asyncio.to_thread(lambda: self._resolve_key(storage_key).exists())

    def _put_sync(self, content: bytes) -> str:
        self._objects.mkdir(parents=True, exist_ok=True)
        storage_key = f"objects/{uuid4().hex}.mvault"
        path = self._resolve_key(storage_key)
        nonce = os.urandom(_NONCE_BYTES)
        ciphertext = self._aesgcm.encrypt(nonce, content, storage_key.encode("utf-8"))
        payload = _HEADER + nonce + ciphertext

        temporary_path = path.with_suffix(".tmp")
        try:
            with temporary_path.open("xb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        except OSError as exc:
            temporary_path.unlink(missing_ok=True)
            raise StorageError(
                code="storage_write_failed",
                message="The protected document could not be stored.",
            ) from exc

        return storage_key

    def _read_sync(self, storage_key: str) -> bytes:
        path = self._resolve_key(storage_key)
        try:
            payload = path.read_bytes()
        except FileNotFoundError as exc:
            raise StorageError(
                code="stored_document_missing",
                message="The protected document object is unavailable.",
                status_code=404,
            ) from exc
        except OSError as exc:
            raise StorageError(
                code="storage_read_failed",
                message="The protected document could not be read.",
            ) from exc

        minimum_size = len(_HEADER) + _NONCE_BYTES + 16
        if len(payload) < minimum_size or not payload.startswith(_HEADER):
            raise StorageIntegrityError()

        nonce_start = len(_HEADER)
        nonce_end = nonce_start + _NONCE_BYTES
        nonce = payload[nonce_start:nonce_end]
        ciphertext = payload[nonce_end:]

        try:
            return self._aesgcm.decrypt(nonce, ciphertext, storage_key.encode("utf-8"))
        except InvalidTag as exc:
            raise StorageIntegrityError() from exc

    def _delete_sync(self, storage_key: str) -> None:
        path = self._resolve_key(storage_key)
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise StorageError(
                code="storage_delete_failed",
                message="The protected document could not be deleted.",
            ) from exc

    def _resolve_key(self, storage_key: str) -> Path:
        key = PurePosixPath(storage_key)
        invalid_key = (
            key.is_absolute()
            or ".." in key.parts
            or len(key.parts) != 2
            or key.parts[0] != "objects"
        )
        if invalid_key:
            raise StorageError(
                code="invalid_storage_key",
                message="The protected document reference is invalid.",
            )

        path = (self._root / Path(*key.parts)).resolve()
        if self._root not in path.parents:
            raise StorageError(
                code="invalid_storage_key",
                message="The protected document reference is invalid.",
            )
        return path
