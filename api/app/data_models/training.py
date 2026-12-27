"""Owner corrections are unreviewed examples. Validation does not approve their use."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .targets import validate_target


Intent = Literal[
    "jira_context", "jira_action", "github_context",
    "github_action", "calendar_context", "calendar_action",
]


class TrainingExampleIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=16000)
    intent: Intent
    ref_date: datetime
    target: dict[str, Any]
    source: str = Field(default="chat", min_length=1, max_length=255)
    created_at: datetime | None = None

    @field_validator("source", mode="before")
    @classmethod
    def default_source(cls, value):
        return "chat" if value is None else value

    @field_validator("prompt", "source")
    @classmethod
    def required_text(cls, value: str) -> str:
        value = value.strip()
        if not value or "\x00" in value:
            raise ValueError("Provide non-blank text without a NUL character.")
        return value

    @field_validator("ref_date", "created_at")
    @classmethod
    def utc_naive(cls, value):
        # Both PostgreSQL tables store UTC as timestamp without time zone.
        if value is None or value.tzinfo is None:
            return value
        try:
            return value.astimezone(timezone.utc).replace(tzinfo=None)
        except OverflowError as error:
            raise ValueError("Timestamp lies outside the supported UTC range.") from error

    @model_validator(mode="after")
    def check_mapping(self):
        validate_target(self.intent, self.target)
        return self


class TrainingExampleOut(BaseModel):
    id: int
    ref_date: datetime
    intent: str
    prompt: str
    target: dict[str, Any]
    source: str
    date_added: datetime
