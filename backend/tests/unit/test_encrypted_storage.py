"""Tests for AES-GCM protected local object storage."""

import os
from pathlib import Path

import pytest

from mask_vault.modules.ingestion.storage import LocalEncryptedStorage, StorageIntegrityError


@pytest.mark.asyncio
async def test_storage_encrypts_round_trip_without_plaintext_on_disk(tmp_path: Path) -> None:
    storage = LocalEncryptedStorage(tmp_path, os.urandom(32))
    plaintext = b"synthetic account number 1234567890"

    key = await storage.put(plaintext)
    stored_path = tmp_path / Path(*key.split("/"))

    assert stored_path.exists()
    assert plaintext not in stored_path.read_bytes()
    assert await storage.read(key) == plaintext

    await storage.delete(key)
    assert not await storage.exists(key)


@pytest.mark.asyncio
async def test_storage_detects_ciphertext_tampering(tmp_path: Path) -> None:
    storage = LocalEncryptedStorage(tmp_path, os.urandom(32))
    key = await storage.put(b"confidential synthetic document")
    stored_path = tmp_path / Path(*key.split("/"))
    payload = bytearray(stored_path.read_bytes())
    payload[-1] ^= 0x01
    stored_path.write_bytes(payload)

    with pytest.raises(StorageIntegrityError):
        await storage.read(key)
