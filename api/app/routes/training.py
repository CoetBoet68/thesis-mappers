from __future__ import annotations

import json
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Response

from app.core.db import get_db_pool
from app.core.security import verify_api_key
from app.data_models.training import TrainingExampleIn, TrainingExampleOut

router = APIRouter(
    prefix="/training-examples",
    tags=["training"],
    dependencies=[Depends(verify_api_key)],
)


@router.post(
    "", response_model=TrainingExampleOut, status_code=201,
    responses={200: {"model": TrainingExampleOut, "description": "Already stored"},
               409: {"description": "The input has a different target"}},
)
async def add_training_example(payload: TrainingExampleIn, response: Response) -> TrainingExampleOut:
    pool = await get_db_pool()
    date_added = payload.created_at or datetime.now(timezone.utc).replace(tzinfo=None)
    target = json.dumps(payload.target, allow_nan=False)
    async with pool.acquire() as conn, conn.transaction(isolation="read_committed"):
        # The service role can only SELECT and INSERT. Serialise equal prompts
        # through commit so a concurrent retry observes the first insertion.
        await conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 742))", payload.prompt
        )
        row = await conn.fetchrow(
            """
            SELECT id, ref_date, intent, prompt, target, source, date_added, target = $4::jsonb AS same
              FROM mapper_training
             WHERE prompt = $1 AND intent = $2 AND ref_date = $3
             ORDER BY same, id LIMIT 1
            """,
            payload.prompt, payload.intent, payload.ref_date, target,
        )
        if row is not None:
            if not row["same"]:
                raise HTTPException(409, "Conflicting correction. Review the existing example first.")
            response.status_code = 200
        else:
            row = await conn.fetchrow(
                """
                INSERT INTO mapper_training (ref_date, intent, prompt, target, source, date_added)
                VALUES ($1, $2, $3, $4::jsonb, $5, $6)
                RETURNING id, ref_date, intent, prompt, target, source, date_added
                """,
                payload.ref_date, payload.intent, payload.prompt, target, payload.source, date_added,
            )
    result = dict(row)
    if isinstance(result["target"], str):
        result["target"] = json.loads(result["target"])
    return TrainingExampleOut(**result)
