"""Multi-account credential and document authorization regression tests."""
from __future__ import annotations

import hashlib
import hmac
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from starlette.requests import Request

from mask_vault.api.v1.endpoints.auth import Credentials, login, signup
from mask_vault.core import identity
from mask_vault.core.accounts import hash_password, normalized_username, verify_password
from mask_vault.core.config import Settings
from mask_vault.models import Base
from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    DocumentType,
    ProcessingJobStatus,
    ProcessingStage,
    SharingPurpose,
)


def test_scrypt_is_salted_and_verifies_correctly() -> None:
    original = "StrongExamplePassphrase!2026"
    first = hash_password(original)
    second = hash_password(original)
    assert first != second
    assert original not in first
    assert verify_password(original, first)
    assert not verify_password("incorrect", first)
    assert not verify_password(original, "invalid-hash")
    assert normalized_username(" Alice.01 ") == "alice.01"
    assert normalized_username("... ") is None


def test_identity_signature_rejects_missing_and_tampered_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "local-testing-identity-secret"
    monkeypatch.setattr(
        identity, "get_settings",
        lambda: Settings(environment="development", identity_signing_secret=secret),
    )
    user_id = uuid4()
    exp = int(time.time()) + 45
    payload = f"{user_id}:{exp}"
    signature = hmac.new(
        secret.encode(), f"mask-vault-identity-v1:{payload}".encode(), hashlib.sha256
    ).hexdigest()
    claim = f"{payload}:{signature}"
    assert identity.require_identity(claim) == user_id
    for malicious in (None, claim.replace(str(user_id), str(uuid4())), f"{user_id}:1:{signature}"):
        with pytest.raises(HTTPException) as exc:
            identity.require_identity(malicious)
        assert exc.value.status_code == 401


@pytest.mark.asyncio
async def test_registered_accounts_are_persistent_and_documents_are_private() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    try:
        async with factory() as session:
            a = await signup(
                Credentials(username="Alice.01", password="SecurePa$$word-2026A"), session
            )
            b = await signup(
                Credentials(username="bob_02", password="SecurePa$$word-2026B"), session
            )
            assert a.id != b.id
            authenticated = await login(
                Credentials(username="alice.01", password="SecurePa$$word-2026A"), session
            )
            assert authenticated.id == a.id
            with pytest.raises(HTTPException) as duplicate:
                await signup(
                    Credentials(username="alice.01", password="SecurePa$$word-2026C"), session
                )
            assert duplicate.value.status_code == 409
            with pytest.raises(HTTPException) as wrong_password:
                await login(Credentials(username="alice.01", password="wrong"), session)
            assert wrong_password.value.status_code == 401
            document = Document(
                id=uuid4(), owner_id=a.id, document_type=DocumentType.BANK_STATEMENT,
                sharing_purpose=SharingPurpose.PROOF_OF_ADDRESS,
                status=DocumentStatus.QUEUED, media_type="image/png",
                file_extension=".png", byte_size=120, page_count=1,
                sha256_hex="a" * 64, storage_key="test-document-storage",
                retention_expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
            job = ProcessingJob(
                document_id=document.id, status=ProcessingJobStatus.QUEUED,
                stage=ProcessingStage.PREPROCESSING, progress_percent=0,
            )
            session.add_all([document, job])
            await session.commit()
            for parameters in (
                {"document_id": str(document.id)},
                {"job_id": str(job.id)},
            ):
                request = Request({
                    "type": "http", "method": "GET", "path": "/api/v1/resource",
                    "headers": [], "query_string": b"", "path_params": parameters,
                })
                await identity.require_resource_owner(request, a.id, session)
                with pytest.raises(HTTPException) as denied:
                    await identity.require_resource_owner(request, b.id, session)
                assert denied.value.status_code == 404
    finally:
        await engine.dispose()
