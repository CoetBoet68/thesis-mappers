from __future__ import annotations

from secrets import compare_digest
from typing import Optional

from fastapi import Header, HTTPException, status

from .config import settings


async def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if not x_api_key or not compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
