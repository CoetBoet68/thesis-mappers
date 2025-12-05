from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.db import init_db_pool, close_db_pool
from app.routes.health import router as health_router
from app.routes.auth import router as auth_router
from app.routes.inference import router as inference_router
from app.routes.training import router as training_router
from app.services.model_loader import load_model, infer_mapping

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mapper.app")

app = FastAPI(title="API Mapper Microservice")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def on_startup() -> None:
    logger.info("[App] Startup: loading model + DB")
    load_model()
    await init_db_pool()

    # WARMUP inference (tiny)
    try:
        logger.info("[App] Warmup: running dummy inference...")
        _, _, latency = infer_mapping(
            intent="calendar_action",
            prompt="ping",
            ref_date=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            max_new_tokens=16,
        )
        logger.info(f"[App] Warmup complete (latency={latency:.3f}s)")
    except Exception as e:
        logger.error("[App] Warmup failed: %s", e)

    logger.info("[App] Startup complete")


@app.on_event("shutdown")
async def on_shutdown() -> None:
    logger.info("[App] Shutdown: closing DB")
    await close_db_pool()
    logger.info("[App] Shutdown complete")


app.include_router(health_router)
app.include_router(auth_router)
app.include_router(inference_router)
app.include_router(training_router)
