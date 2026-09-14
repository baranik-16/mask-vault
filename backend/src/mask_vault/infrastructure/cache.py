"""Redis client and connectivity helpers."""

from redis.asyncio import Redis

from mask_vault.core.config import get_settings

settings = get_settings()
redis_client: Redis = Redis.from_url(settings.redis_url, decode_responses=True)


async def redis_is_ready() -> bool:
    """Return whether Redis responds to PING."""

    try:
        return bool(await redis_client.ping())
    except Exception:  # Readiness must report failure instead of crashing the API.
        return False


async def close_redis() -> None:
    """Release the Redis connection pool during application shutdown."""

    await redis_client.aclose()
