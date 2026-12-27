from __future__ import annotations

from typing import Optional

import asyncpg
import logging

from .config import settings

logger = logging.getLogger("mapper.db")

_DB_POOL: Optional[asyncpg.Pool] = None


async def init_db_pool() -> asyncpg.Pool:
    global _DB_POOL

    if _DB_POOL is not None:
        logger.info("[DB] Pool already exists, returning existing pool.")
        return _DB_POOL

    # asyncpg reads PGSSLMODE and PGSSLROOTCERT directly from the process environment.
    _DB_POOL = await asyncpg.create_pool(
        host=settings.db_host,
        port=settings.db_port,
        user=settings.db_user,
        password=settings.db_password,
        database=settings.db_name,
        min_size=1,
        max_size=10,
    )
    logger.info("[DB] Connection pool successfully created.")
    return _DB_POOL


async def get_db_pool() -> asyncpg.Pool:
    global _DB_POOL
    if _DB_POOL is None:
        logger.info("[DB] Pool not initialized, calling init_db_pool()...")
        return await init_db_pool()

    logger.info("[DB] Returning existing DB pool.")
    return _DB_POOL


async def close_db_pool() -> None:
    global _DB_POOL
    if _DB_POOL is None:
        logger.info("[DB] close_db_pool called, but pool is already None.")
        return

    logger.info("[DB] Closing DB pool...")
    try:
        await _DB_POOL.close()
        logger.info("[DB] DB pool closed successfully.")
    except Exception as e:
        logger.error("[DB] Error closing pool: %s", type(e).__name__)

    _DB_POOL = None
