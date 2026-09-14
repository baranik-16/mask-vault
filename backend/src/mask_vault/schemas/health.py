"""Health and readiness response contracts."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    service: str
    version: str
    status: Literal["ok"]
    environment: str


class DependencyStatus(BaseModel):
    postgres: bool
    redis: bool
    encrypted_storage: bool


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded"]
    dependencies: DependencyStatus
