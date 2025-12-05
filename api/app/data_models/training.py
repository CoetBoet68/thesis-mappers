from __future__ import annotations

from datetime import datetime
from typing import Optional, Any, Dict

from pydantic import BaseModel, Field


class TrainingExampleIn(BaseModel):
    ref_date: datetime = Field(
        ..., description="Reference date used when building the instruction"
    )
    intent: str = Field(..., description="Intent name (jira_context, github_action, etc.)")
    prompt: str = Field(..., description="User-facing natural language request")
    target: Dict[str, Any] = Field(
        ..., description="Ground-truth JSON mapping for this example"
    )
    source: Optional[str] = Field(
        default="chat",
        description='Source of the example, e.g. "chat" or "initial_csv"',
    )
    created_at: Optional[datetime] = Field(
        default=None,
        description="Optional creation timestamp; if omitted, DB default or now() is used",
    )


class TrainingExampleOut(BaseModel):
    id: int
    ref_date: datetime
    intent: str
    prompt: str
    target: Dict[str, Any]
    source: str
    date_added: datetime
