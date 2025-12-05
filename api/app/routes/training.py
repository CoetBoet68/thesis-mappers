from __future__ import annotations

from datetime import datetime, timezone
from fastapi import APIRouter, Depends
import json

from app.core.security import verify_api_key
from app.core.db import get_db_pool
from app.data_models.training import TrainingExampleIn, TrainingExampleOut

router = APIRouter(
    prefix="/training-examples",
    tags=["training"],
    dependencies=[Depends(verify_api_key)],
)


def _to_utc_naive(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


@router.post("", response_model=TrainingExampleOut, status_code=201)
async def add_training_example(payload: TrainingExampleIn) -> TrainingExampleOut:
    pool = await get_db_pool()

    ref_date = _to_utc_naive(payload.ref_date)
    date_added = payload.created_at or datetime.now(timezone.utc)
    date_added = _to_utc_naive(date_added)

    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO mapper_training (ref_date, intent, prompt, target, source, date_added)
            VALUES ($1, $2, $3, $4::jsonb, $5, $6)
            RETURNING id, ref_date, intent, prompt, target, source, date_added
            """,
            ref_date,
            payload.intent,
            payload.prompt,
            json.dumps(payload.target),   # dict -> JSON string
            payload.source or "chat",
            date_added,
        )

    target_value = row["target"]
    if isinstance(target_value, str):
        target_value = json.loads(target_value)

    return TrainingExampleOut(
        id=row["id"],
        ref_date=row["ref_date"],
        intent=row["intent"],
        prompt=row["prompt"],
        target=target_value,
        source=row["source"],
        date_added=row["date_added"],
    )
