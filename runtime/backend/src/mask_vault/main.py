"""Mask-Vault FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from logging import getLogger

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from mask_vault import __version__
from mask_vault.api.errors import app_error_handler
from mask_vault.api.router import router as api_router
from mask_vault.core.config import get_settings
from mask_vault.core.exceptions import AppError
from mask_vault.core.logging import configure_logging
from mask_vault.infrastructure.cache import close_redis
from mask_vault.infrastructure.database import dispose_database

settings = get_settings()
configure_logging(settings.log_level)
logger = getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Manage process-level resources without loading heavyweight ML models."""

    settings.runtime_storage_path.mkdir(parents=True, exist_ok=True)
    logger.info(
        "api_started",
        extra={"environment": settings.environment, "version": __version__},
    )
    yield
    await close_redis()
    await dispose_database()
    logger.info("api_stopped")


def create_application() -> FastAPI:
    """Application factory used by Uvicorn and tests."""

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
        openapi_url="/openapi.json" if not settings.is_production else None,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )
    app.add_exception_handler(AppError, app_error_handler)
    app.include_router(api_router)
    return app


app = create_application()
