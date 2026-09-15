"""API health contract tests."""

import pytest
from httpx import ASGITransport, AsyncClient

from mask_vault import __version__
from mask_vault.main import app


@pytest.mark.asyncio
async def test_health_endpoint_returns_service_metadata() -> None:
    transport = ASGITransport(app=app)

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/api/v1/health"
        )

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "ok"
    assert payload["service"] == "Mask-Vault API"
    assert payload["version"] == __version__


def test_openapi_exposes_detection_endpoints() -> None:
    openapi = app.openapi()

    assert (
        "/api/v1/documents/{document_id}/detections"
        in openapi["paths"]
    )

    assert (
        "/api/v1/documents/{document_id}/visual-detections"
        in openapi["paths"]
    )

    assert (
        "/api/v1/documents/{document_id}/policy"
        in openapi["paths"]
    )