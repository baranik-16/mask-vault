"""Operational health endpoints."""

import asyncio

from fastapi import APIRouter, Response, status

from mask_vault import __version__
from mask_vault.core.config import get_settings
from mask_vault.infrastructure.cache import redis_is_ready
from mask_vault.infrastructure.database import database_is_ready
from mask_vault.schemas.health import DependencyStatus, HealthResponse, ReadinessResponse

router = APIRouter(tags=["system"])
settings = get_settings()


def encrypted_storage_is_ready() -> bool:
    """Return whether protected local storage has a valid key and runtime directory."""

    try:
        settings.storage_key_bytes()
    except ValueError:
        return False
    return settings.runtime_storage_path.exists() and settings.runtime_storage_path.is_dir()


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        service=settings.app_name,
        version=__version__,
        status="ok",
        environment=settings.environment,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse}},
)
async def readiness(response: Response) -> ReadinessResponse:
    postgres_ready, redis_ready = await asyncio.gather(
        database_is_ready(),
        redis_is_ready(),
    )
    storage_ready = encrypted_storage_is_ready()
    ready = postgres_ready and redis_ready and storage_ready

    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status="ready" if ready else "degraded",
        dependencies=DependencyStatus(
            postgres=postgres_ready,
            redis=redis_ready,
            encrypted_storage=storage_ready,
        ),
    )
