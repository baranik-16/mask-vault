
"""Version 1 API router."""

from fastapi import APIRouter, Depends

from mask_vault.api.v1.endpoints import auth, documents, health, jobs
from mask_vault.core.identity import require_resource_owner
from mask_vault.core.security import require_api_authentication

router = APIRouter()

router.include_router(health.router)

protected_dependencies = [
    Depends(require_api_authentication),
    Depends(require_resource_owner),
]

router.include_router(
    auth.router,
    dependencies=[Depends(require_api_authentication)],
)

router.include_router(
    documents.router,
    dependencies=protected_dependencies,
)
router.include_router(
    jobs.router,
    dependencies=protected_dependencies,
)
