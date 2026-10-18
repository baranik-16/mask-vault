"""Tests for HTTP response security hardening."""

from __future__ import annotations

from starlette.responses import Response

from mask_vault.core.http_security import (
    apply_security_headers,
)


def test_common_security_headers_are_applied() -> None:
    response = Response()

    apply_security_headers(
        response,
        request_path="/api/v1/health",
        api_prefix="/api/v1",
        production=False,
    )

    assert (
        response.headers[
            "x-content-type-options"
        ]
        == "nosniff"
    )

    assert (
        response.headers[
            "x-frame-options"
        ]
        == "DENY"
    )

    assert (
        response.headers[
            "referrer-policy"
        ]
        == "no-referrer"
    )

    assert (
        response.headers[
            "permissions-policy"
        ]
        == "camera=(), microphone=(), geolocation=()"
    )


def test_document_routes_are_not_cacheable() -> None:
    response = Response()

    apply_security_headers(
        response,
        request_path=(
            "/api/v1/documents/"
            "11111111-1111-1111-1111-111111111111"
        ),
        api_prefix="/api/v1",
        production=False,
    )

    assert (
        response.headers[
            "cache-control"
        ]
        == "no-store"
    )

    assert (
        response.headers[
            "pragma"
        ]
        == "no-cache"
    )


def test_job_routes_are_not_cacheable() -> None:
    response = Response()

    apply_security_headers(
        response,
        request_path=(
            "/api/v1/jobs/"
            "11111111-1111-1111-1111-111111111111"
        ),
        api_prefix="/api/v1",
        production=False,
    )

    assert (
        response.headers[
            "cache-control"
        ]
        == "no-store"
    )


def test_health_route_is_not_forced_to_no_store() -> None:
    response = Response()

    apply_security_headers(
        response,
        request_path="/api/v1/health",
        api_prefix="/api/v1",
        production=False,
    )

    assert (
        "cache-control"
        not in response.headers
    )


def test_existing_stricter_cache_policy_is_preserved() -> None:
    response = Response(
        headers={
            "Cache-Control": (
                "no-store, max-age=0"
            )
        }
    )

    apply_security_headers(
        response,
        request_path=(
            "/api/v1/documents/"
            "11111111-1111-1111-1111-111111111111/"
            "sanitized"
        ),
        api_prefix="/api/v1",
        production=False,
    )

    assert (
        response.headers[
            "cache-control"
        ]
        == "no-store, max-age=0"
    )


def test_hsts_is_production_only() -> None:
    development_response = Response()

    apply_security_headers(
        development_response,
        request_path="/api/v1/health",
        api_prefix="/api/v1",
        production=False,
    )

    assert (
        "strict-transport-security"
        not in development_response.headers
    )

    production_response = Response()

    apply_security_headers(
        production_response,
        request_path="/api/v1/health",
        api_prefix="/api/v1",
        production=True,
    )

    assert (
        production_response.headers[
            "strict-transport-security"
        ]
        == "max-age=31536000; includeSubDomains"
    )
