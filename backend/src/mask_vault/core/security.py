"""API authentication controls for sensitive Mask-Vault routes."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from mask_vault.core.config import get_settings

_bearer_scheme = HTTPBearer(
    auto_error=False,
)


def require_api_authentication(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(_bearer_scheme),
    ],
) -> None:
    """Require the configured API bearer credential for protected routes.

    Development and test environments remain usable without a configured
    credential. Staging and production fail closed when authentication has
    not been configured.
    """

    settings = get_settings()

    configured_secret = (
        settings.api_bearer_token.get_secret_value()
        if settings.api_bearer_token is not None
        else ""
    )

    configured_secret = configured_secret.strip()

    if not configured_secret:
        if settings.environment in {
            "development",
            "test",
        }:
            return

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is unavailable.",
        )

    if credentials is None:
        raise _authentication_error()

    if credentials.scheme.lower() != "bearer":
        raise _authentication_error()

    supplied = credentials.credentials.encode(
        "utf-8"
    )

    expected = configured_secret.encode(
        "utf-8"
    )

    if not secrets.compare_digest(
        supplied,
        expected,
    ):
        raise _authentication_error()


def _authentication_error() -> HTTPException:
    """Return the generic challenge used for all credential failures."""

    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing bearer credential.",
        headers={
            "WWW-Authenticate": "Bearer",
        },
    )
