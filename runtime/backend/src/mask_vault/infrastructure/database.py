"""PostgreSQL engine, session factory, and connectivity helpers."""

from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from mask_vault.core.config import get_settings

settings = get_settings()

engine: AsyncEngine = create_async_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_recycle=1800,
)
SessionFactory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def get_database_session() -> AsyncIterator[AsyncSession]:
    """Provide one async SQLAlchemy session per API request."""

    async with SessionFactory() as session:
        yield session


async def database_is_ready() -> bool:
    """Return whether a lightweight PostgreSQL round-trip succeeds."""

    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


async def dispose_database() -> None:
    """Dispose pooled database connections during application shutdown."""

    await engine.dispose()
