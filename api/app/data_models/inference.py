from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    conversation: bool = False
    intent: str = Field(..., description="Intent name to select the mapping prompt")
    prompt: str = Field(..., description="User request to map")
    ref_date: Optional[datetime] = Field(
        default=None,
        description="Reference date; if omitted, server will use now() in UTC",
    )
    max_new_tokens: int = Field(
        default=256,
        ge=8,
        le=512,
        description="Max new tokens for generation",
    )


class InferenceResponse(BaseModel):
    intent: str
    ref_date: datetime
    prompt: str
    raw_output: str = Field(..., description="Raw text returned by the model")
    output_json: Optional[Dict[str, Any]] = Field(
        default=None, description="Parsed JSON from the model output, if parsing succeeded"
    )
    latency_seconds: float
