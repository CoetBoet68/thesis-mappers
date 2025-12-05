from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.config import settings
from app.core.security import verify_api_key

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/verify", dependencies=[Depends(verify_api_key)])
async def verify_auth():
    return {
        "status": "ok",
        "api_key_configured": bool(settings.api_key),
    }
