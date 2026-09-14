"""Top-level API router."""

from fastapi import APIRouter

from mask_vault.api.v1.router import router as v1_router
from mask_vault.core.config import get_settings

settings = get_settings()
router = APIRouter()
router.include_router(v1_router, prefix=settings.api_v1_prefix)
