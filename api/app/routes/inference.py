from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.security import verify_api_key
from app.data_models.inference import InferenceRequest, InferenceResponse
from app.services.model_loader import infer_mapping
from app.services.prompts import BASE_PROMPTS
from app.services.work import personal_plan

router = APIRouter(
    prefix="/infer",
    tags=["inference"],
    dependencies=[Depends(verify_api_key)],
)


@router.post("", response_model=InferenceResponse)
async def infer_endpoint(payload: InferenceRequest) -> InferenceResponse:
    if not payload.prompt.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="prompt must not be empty",
        )

    if payload.intent not in BASE_PROMPTS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown intent '{payload.intent}'",
        )

    ref_date = payload.ref_date or datetime.now(timezone.utc)
    ref_date_str = ref_date.isoformat().replace("+00:00", "Z")

    if payload.conversation:
        import json
        from time import perf_counter
        start = perf_counter()
        plan = personal_plan(payload.intent, payload.prompt)
        if plan:
            return InferenceResponse(
                intent=payload.intent, ref_date=ref_date, prompt=payload.prompt,
                raw_output=json.dumps(plan), output_json=plan,
                latency_seconds=perf_counter() - start,
            )
    raw, parsed, latency = infer_mapping(
        intent=payload.intent,
        prompt=payload.prompt,
        ref_date=ref_date_str,
        max_new_tokens=payload.max_new_tokens,
    )

    if parsed is None:
        pass

    return InferenceResponse(
        intent=payload.intent,
        ref_date=ref_date,
        prompt=payload.prompt,
        raw_output=raw,
        output_json=parsed,
        latency_seconds=latency,
    )
