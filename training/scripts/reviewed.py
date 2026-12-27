"""Require an explicitly pinned feedback snapshot. Database rows alone are never approvals."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "api"))
from app.data_models.training import TrainingExampleIn  # noqa: E402


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int = Field(strict=True, gt=0)
    decision: Literal["approve"]
    reviewer: str = Field(pattern=r"\S")
    reviewed_at: AwareDatetime
    example: TrainingExampleIn


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["feedback-v1"]
    service: Literal["mapper"]
    collection_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    decisions_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    approved: list[Approval] = Field(min_length=1)


def load_approved() -> list[TrainingExampleIn]:
    filename = os.getenv("REVIEWED_DATASET")
    digest = os.getenv("REVIEWED_SHA256", "")
    if not filename or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Provide REVIEWED_DATASET and its pinned REVIEWED_SHA256.")
    raw = Path(filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Reviewed snapshot checksum mismatch.")
    try:
        snapshot = Snapshot.model_validate_json(raw)
    except ValidationError:
        raise ValueError("Invalid reviewed snapshot or example. Check the private review file.") from None

    examples = []
    ids = set()
    seen = set()
    for row in snapshot.approved:
        example = row.example
        key = (example.prompt, example.intent, example.ref_date)
        if row.id in ids or key in seen:
            raise ValueError("The reviewed snapshot contains duplicate or conflicting inputs.")
        ids.add(row.id)
        seen.add(key)
        examples.append(example)
    print(f"Using {len(examples)} approved mapper examples from SHA-256 {digest}")
    return examples


def model_files(directory: Path):
    """Upload only deployable weights, tokenizer files and manifest after opt-in."""
    metadata = {
        "config.json", "generation_config.json", "manifest.json", "label_map.json",
        "model.safetensors.index.json", "pytorch_model.bin.index.json",
        "tokenizer.json", "tokenizer_config.json", "added_tokens.json",
        "special_tokens_map.json", "vocab.txt", "vocab.json", "merges.txt",
        "tokenizer.model", "spiece.model", "tokenizer.tiktoken", "chat_template.jinja",
    }
    for path in sorted(directory.iterdir()):
        if path.is_symlink() or not path.is_file():
            continue
        if path.name in metadata or re.fullmatch(
            r"(?:model|pytorch_model)(?:-[0-9]+-of-[0-9]+)?[.](?:safetensors|bin)", path.name
        ):
            yield path
