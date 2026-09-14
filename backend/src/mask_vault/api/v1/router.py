"""Version 1 API router."""

from fastapi import APIRouter

from mask_vault.api.v1.endpoints import documents, health, jobs

router = APIRouter()

router.include_router(health.router)
router.include_router(documents.router)
router.include_router(jobs.router)
