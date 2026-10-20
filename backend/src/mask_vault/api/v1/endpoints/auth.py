"""Server-to-server registration and login for username/password accounts."""
from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from mask_vault.core.accounts import (
    hash_password,
    normalized_username,
    password_is_acceptable,
    verify_password,
)
from mask_vault.infrastructure.database import get_database_session
from mask_vault.models.user import User

router = APIRouter(prefix="/auth", tags=["authentication"])


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=300)


class RegisteredAccount(BaseModel):
    id: UUID
    username: str


@router.post("/signup", response_model=RegisteredAccount, status_code=201)
async def signup(
    request: Credentials,
    session: Annotated[AsyncSession, Depends(get_database_session)],
) -> RegisteredAccount:
    username = normalized_username(request.username)
    if username is None or username.startswith("__"):
        raise HTTPException(
            status_code=422,
            detail=(
                "Username must be 3-32 characters, starting with a letter; "
                "use only letters, digits, dots, underscores and hyphens."
            ),
        )
    if not password_is_acceptable(request.password):
        raise HTTPException(
            status_code=422,
            detail="Password must contain at least 12 characters (max 256 bytes).",
        )
    user = User(username=username, password_hash=hash_password(request.password), is_active=True)
    session.add(user)
    try:
        await session.commit()
        await session.refresh(user)
    except IntegrityError:
        await session.rollback()
        raise HTTPException(status_code=409, detail="This username is unavailable.") from None
    return RegisteredAccount(id=user.id, username=user.username)


@router.post("/login", response_model=RegisteredAccount)
async def login(
    request: Credentials,
    session: Annotated[AsyncSession, Depends(get_database_session)],
) -> RegisteredAccount:
    username = normalized_username(request.username)
    user = (
        await session.scalar(
            select(User).where(User.username == username, User.is_active.is_(True))
        )
        if username is not None else None
    )
    if user is None or not verify_password(request.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    return RegisteredAccount(id=user.id, username=user.username)
