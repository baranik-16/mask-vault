"""Central API error handlers."""

from fastapi import Request
from fastapi.responses import JSONResponse

from mask_vault.core.exceptions import AppError


async def app_error_handler(_: Request, exc: Exception) -> JSONResponse:
    """Render application errors without leaking internal exception details."""

    if not isinstance(exc, AppError):
        raise exc

    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
    )
