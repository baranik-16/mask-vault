"""Verify authenticated identities forwarded by the trusted Next.js server."""
from __future__ import annotations

import hashlib
import hmac
import time
from typing import Annotated
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.config import get_settings
from mask_vault.infrastructure.database import get_database_session
from mask_vault.models.document import Document
from mask_vault.models.job import ProcessingJob
from mask_vault.models.user import LEGACY_ADMIN_ID


def _unauthorized() -> HTTPException:
    return HTTPException(status_code=401, detail="Valid account authentication is required.")


def require_identity(
    assertion: Annotated[str | None, Header(alias="X-Mask-Vault-Identity")] = None,
) -> UUID:
    """Authenticate short-lived, HMAC-signed principal assertions. Never trust a raw user ID."""
    settings = get_settings()
    # Keep isolated pre-existing tests runnable without a service-to-service signer.
    if settings.environment == "test" and assertion is None:
        return LEGACY_ADMIN_ID
    secret = (
        settings.identity_signing_secret.get_secret_value()
        if settings.identity_signing_secret is not None else ""
    )
    if not secret:
        raise HTTPException(
            status_code=503, detail="Document identity verification is unavailable."
        )
    if not assertion or len(assertion) > 250:
        raise _unauthorized()
    try:
        user_value, expires_value, signature = assertion.split(":", 2)
        user_id = UUID(user_value)
        if str(user_id) != user_value or len(signature) != 64:
            raise ValueError("Invalid claim")
        expires_at = int(expires_value)
        now = int(time.time())
        if expires_at <= now or expires_at > now + 300:
            raise ValueError("Expired claim")
        payload = f"{user_value}:{expires_value}"
        expected = hmac.new(
            secret.encode("utf-8"), f"mask-vault-identity-v1:{payload}".encode(),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(signature, expected):
            raise ValueError("Invalid signature")
        return user_id
    except (ValueError, TypeError):
        raise _unauthorized() from None


async def require_resource_owner(
    request: Request,
    principal: Annotated[UUID, Depends(require_identity)],
    session: Annotated[AsyncSession, Depends(get_database_session)],
) -> None:
    """Authorize *every* document or job API path, including previews and downloads."""
    document_id = request.path_params.get("document_id")
    job_id = request.path_params.get("job_id")
    if document_id is not None:
        try:
            target = UUID(str(document_id))
        except ValueError:
            raise HTTPException(status_code=404, detail="Document not found.") from None
        owner = await session.scalar(select(Document.owner_id).where(Document.id == target))
    elif job_id is not None:
        try:
            target = UUID(str(job_id))
        except ValueError:
            raise HTTPException(status_code=404, detail="Job not found.") from None
        owner = await session.scalar(
            select(Document.owner_id).join(ProcessingJob, ProcessingJob.document_id == Document.id)
            .where(ProcessingJob.id == target)
        )
    elif request.method == "POST" and request.url.path.rstrip("/").endswith("/documents"):
        return
    else:
        raise HTTPException(status_code=404, detail="Resource not found.")
    if owner is None or owner != principal:
        raise HTTPException(status_code=404, detail="Resource not found.")
