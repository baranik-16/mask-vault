"""HTTP response hardening for the Mask-Vault API."""

from __future__ import annotations

from starlette.responses import Response


def apply_security_headers(
    response: Response,
    *,
    request_path: str,
    api_prefix: str,
    production: bool,
) -> None:
    """Apply browser and caching protections without weakening endpoint headers."""

    response.headers.setdefault(
        "X-Content-Type-Options",
        "nosniff",
    )
    response.headers.setdefault(
        "X-Frame-Options",
        "DENY",
    )
    response.headers.setdefault(
        "Referrer-Policy",
        "no-referrer",
    )
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(), microphone=(), geolocation=()",
    )

    if _is_sensitive_api_path(
        request_path=request_path,
        api_prefix=api_prefix,
    ):
        response.headers.setdefault(
            "Cache-Control",
            "no-store",
        )
        response.headers.setdefault(
            "Pragma",
            "no-cache",
        )

    if production:
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )


def _is_sensitive_api_path(
    *,
    request_path: str,
    api_prefix: str,
) -> bool:
    normalized_prefix = api_prefix.rstrip(
        "/"
    )

    protected_roots = (
        f"{normalized_prefix}/documents",
        f"{normalized_prefix}/jobs",
    )

    return any(
        request_path == root
        or request_path.startswith(
            f"{root}/"
        )
        for root in protected_roots
    )
