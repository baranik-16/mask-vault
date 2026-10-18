"""Security tests for protected Mask-Vault API routes."""

from __future__ import annotations

import asyncio

from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient

from mask_vault.core import security
from mask_vault.core.config import Settings
from mask_vault.core.security import require_api_authentication


def _protected_test_app() -> FastAPI:
    app = FastAPI()

    @app.get(
        "/protected",
        dependencies=[
            Depends(
                require_api_authentication
            )
        ],
    )
    async def protected() -> dict[str, str]:
        return {
            "status": "ok",
        }

    return app


async def _get(
    app: FastAPI,
    *,
    authorization: str | None = None,
) -> tuple[int, dict[str, str], str | None]:
    headers = {}

    if authorization is not None:
        headers[
            "Authorization"
        ] = authorization

    async with AsyncClient(
        transport=ASGITransport(
            app=app
        ),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/protected",
            headers=headers,
        )

    return (
        response.status_code,
        dict(
            response.headers
        ),
        (
            response.json().get(
                "status"
            )
            if response.status_code == 200
            else None
        ),
    )


def test_development_without_token_remains_available(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: Settings(
            environment="development"
        ),
    )

    status_code, _, result = asyncio.run(
        _get(
            _protected_test_app()
        )
    )

    assert status_code == 200
    assert result == "ok"


def test_configured_token_requires_bearer_credentials(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: Settings(
            environment="test",
            api_bearer_token=(
                "correct-test-token-value"
            ),
        ),
    )

    status_code, headers, _ = asyncio.run(
        _get(
            _protected_test_app()
        )
    )

    assert status_code == 401
    assert (
        headers[
            "www-authenticate"
        ]
        == "Bearer"
    )


def test_invalid_bearer_token_is_rejected(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: Settings(
            environment="test",
            api_bearer_token=(
                "correct-test-token-value"
            ),
        ),
    )

    status_code, headers, _ = asyncio.run(
        _get(
            _protected_test_app(),
            authorization=(
                "Bearer wrong-token-value"
            ),
        )
    )

    assert status_code == 401
    assert (
        headers[
            "www-authenticate"
        ]
        == "Bearer"
    )


def test_correct_bearer_token_is_accepted(
    monkeypatch,
) -> None:
    token = (
        "correct-test-token-value"
    )

    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: Settings(
            environment="test",
            api_bearer_token=token,
        ),
    )

    status_code, _, result = asyncio.run(
        _get(
            _protected_test_app(),
            authorization=(
                f"Bearer {token}"
            ),
        )
    )

    assert status_code == 200
    assert result == "ok"


def test_production_without_token_fails_closed(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: Settings(
            environment="production"
        ),
    )

    status_code, _, _ = asyncio.run(
        _get(
            _protected_test_app()
        )
    )

    assert status_code == 503


def test_configured_secret_is_redacted_from_settings_repr() -> None:
    token = (
        "do-not-expose-this-test-secret"
    )

    settings = Settings(
        environment="test",
        api_bearer_token=token,
    )

    assert token not in repr(
        settings
    )

    assert (
        settings.api_bearer_token
        is not None
    )

    assert (
        settings.api_bearer_token.get_secret_value()
        == token
    )


def test_constant_time_comparison_is_used(
    monkeypatch,
) -> None:
    calls: list[
        tuple[bytes, bytes]
    ] = []

    def fake_compare_digest(
        supplied: bytes,
        expected: bytes,
    ) -> bool:
        calls.append(
            (
                supplied,
                expected,
            )
        )

        return True

    monkeypatch.setattr(
        security.secrets,
        "compare_digest",
        fake_compare_digest,
    )

    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: Settings(
            environment="test",
            api_bearer_token=(
                "configured-test-token"
            ),
        ),
    )

    status_code, _, result = asyncio.run(
        _get(
            _protected_test_app(),
            authorization=(
                "Bearer supplied-test-token"
            ),
        )
    )

    assert status_code == 200
    assert result == "ok"

    assert calls == [
        (
            b"supplied-test-token",
            b"configured-test-token",
        )
    ]


def test_document_and_job_routers_have_authentication_dependency() -> None:
    from mask_vault.api.v1.router import router

    protected_prefixes = {
        "/documents",
        "/jobs",
    }

    matched: set[str] = set()

    for included in router.routes:
        original_router = getattr(
            included,
            "original_router",
            None,
        )

        include_context = getattr(
            included,
            "include_context",
            None,
        )

        router_prefix = getattr(
            original_router,
            "prefix",
            None,
        )

        if router_prefix not in protected_prefixes:
            continue

        matched.add(
            router_prefix
        )

        dependencies = getattr(
            include_context,
            "dependencies",
            [],
        )

        dependency_calls = {
            getattr(
                dependency,
                "dependency",
                None,
            )
            for dependency in dependencies
        }

        assert (
            require_api_authentication
            in dependency_calls
        )

    assert matched == protected_prefixes


def test_health_routes_have_no_authentication_dependency() -> None:
    from mask_vault.api.v1.router import router

    matched_health_router = False

    for included in router.routes:
        original_router = getattr(
            included,
            "original_router",
            None,
        )

        include_context = getattr(
            included,
            "include_context",
            None,
        )

        if original_router is None:
            continue

        endpoint_paths = {
            getattr(
                endpoint,
                "path",
                None,
            )
            for endpoint in getattr(
                original_router,
                "routes",
                [],
            )
        }

        if not {
            "/health",
            "/ready",
        }.issubset(
            endpoint_paths
        ):
            continue

        matched_health_router = True

        dependencies = getattr(
            include_context,
            "dependencies",
            [],
        )

        dependency_calls = {
            getattr(
                dependency,
                "dependency",
                None,
            )
            for dependency in dependencies
        }

        assert (
            require_api_authentication
            not in dependency_calls
        )

    assert matched_health_router is True

