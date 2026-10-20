"""Persisted identities for private document workspaces."""
from __future__ import annotations

from uuid import UUID, uuid4

from sqlalchemy import Boolean, String
from sqlalchemy.orm import Mapped, mapped_column

from mask_vault.models.base import Base, TimestampMixin

LEGACY_ADMIN_ID = UUID("00000000-0000-4000-8000-000000000001")


class User(TimestampMixin, Base):
    """Locally registered account; passwords are never stored in plaintext."""

    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    username: Mapped[str] = mapped_column(String(32), nullable=False, unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
