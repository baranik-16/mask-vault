"""HTTP tests for verified sanitized document download."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from mask_vault.infrastructure.database import (
    get_database_session,
)
from mask_vault.main import app
from mask_vault.models import Base
from mask_vault.models.artifact import (
    ArtifactKind,
    DocumentArtifact,
)
from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob
from mask_vault.modules.ingestion.dependencies import (
    get_document_storage,
)
from mask_vault.modules.ingestion.storage import (
    LocalEncryptedStorage,
)
from mask_vault.modules.ingestion.types import (
    DocumentStatus,
    DocumentType,
    ProcessingJobStatus,
    ProcessingStage,
    SharingPurpose,
)


@pytest.mark.asyncio
async def test_sanitized_download_returns_only_verified_output(
    tmp_path: Path,
) -> None:
    engine = create_async_engine(
        "sqlite+aiosqlite:///"
        f"{(tmp_path / 'endpoint.db').as_posix()}"
    )

    session_factory = async_sessionmaker(
        engine,
        expire_on_commit=False,
    )

    async with engine.begin() as connection:
        await connection.run_sync(
            Base.metadata.create_all
        )

    storage = LocalEncryptedStorage(
        tmp_path / "storage",
        os.urandom(32),
    )

    original_bytes = (
        b"ORIGINAL PRIVATE DOCUMENT"
    )

    sanitized_bytes = (
        b"VERIFIED SANITIZED DOCUMENT"
    )

    async with session_factory() as session:
        source_key = await storage.put(
            original_bytes
        )

        document = Document(
            document_type=(
                DocumentType.BANK_STATEMENT
            ),
            sharing_purpose=(
                SharingPurpose.PROOF_OF_ADDRESS
            ),
            status=DocumentStatus.COMPLETED,
            media_type="application/pdf",
            file_extension=".pdf",
            byte_size=len(
                original_bytes
            ),
            page_count=1,
            sha256_hex=sha256(
                original_bytes
            ).hexdigest(),
            storage_key=source_key,
            retention_expires_at=(
                datetime.now(UTC)
                + timedelta(days=1)
            ),
        )

        session.add(
            document
        )

        await session.flush()

        session.add(
            ProcessingJob(
                document_id=document.id,
                status=(
                    ProcessingJobStatus.COMPLETED
                ),
                stage=ProcessingStage.COMPLETE,
                progress_percent=100,
                completed_at=datetime.now(UTC),
            )
        )

        sanitized_key = await storage.put(
            sanitized_bytes
        )

        session.add(
            DocumentArtifact(
                document_id=document.id,
                kind=(
                    ArtifactKind.SANITIZED_DOCUMENT
                ),
                storage_key=sanitized_key,
                media_type="application/pdf",
                byte_size=len(
                    sanitized_bytes
                ),
                sha256_hex=sha256(
                    sanitized_bytes
                ).hexdigest(),
                page_number=None,
            )
        )

        await session.commit()

        document_id = document.id

    async def override_database_session(
    ) -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[
        get_database_session
    ] = override_database_session

    app.dependency_overrides[
        get_document_storage
    ] = lambda: storage

    # Authenticate this legacy endpoint test as the document owner.
    from mask_vault.core.identity import require_identity
    from mask_vault.models.user import LEGACY_ADMIN_ID

    app.dependency_overrides[
        require_identity
    ] = lambda: LEGACY_ADMIN_ID

    try:
        transport = ASGITransport(
            app=app
        )

        async with AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            response = await client.get(
                "/api/v1/documents/"
                f"{document_id}/sanitized"
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200

    assert (
        response.content
        == sanitized_bytes
    )

    assert (
        response.content
        != original_bytes
    )

    assert (
        response.headers["content-type"]
        == "application/pdf"
    )

    assert (
        response.headers[
            "content-disposition"
        ].startswith(
            'attachment; filename="'
            "mask-vault-sanitized-"
        )
    )

    assert (
        response.headers["cache-control"]
        == (
            "no-store, no-cache, "
            "must-revalidate, max-age=0"
        )
    )

    assert (
        response.headers["pragma"]
        == "no-cache"
    )

    assert (
        response.headers[
            "x-content-type-options"
        ]
        == "nosniff"
    )

    assert (
        response.headers["etag"]
        == (
            '"'
            + sha256(
                sanitized_bytes
            ).hexdigest()
            + '"'
        )
    )

    await engine.dispose()
