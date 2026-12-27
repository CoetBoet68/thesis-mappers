from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import boto3
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, T5Tokenizer

from app.core.config import settings

import logging

logger = logging.getLogger("mapper.model")

_MODEL: Optional[torch.nn.Module] = None
_TOKENIZER = None
_DEVICE: Optional[torch.device] = None

CACHE_ROOT = Path(settings.model_cache_dir)


def _build_s3_client():
    if not (
        settings.scw_endpoint and settings.scw_access_key and settings.scw_secret_key
    ):
        raise RuntimeError(
            "Missing SCW_S3_ENDPOINT / SCW_S3_ACCESS_KEY / SCW_S3_SECRET_KEY env vars"
        )

    session = boto3.session.Session()
    return session.client(
        "s3",
        region_name=settings.scw_region,
        endpoint_url=settings.scw_endpoint,
        aws_access_key_id=settings.scw_access_key,
        aws_secret_access_key=settings.scw_secret_key,
    )


def _download_model_run_if_needed(run_name: str) -> Path:
    if not settings.scw_bucket:
        raise RuntimeError("SCW_S3_BUCKET env var is required to load model from S3")

    local_dir = CACHE_ROOT / run_name
    if (local_dir / "config.json").exists():
        return local_dir

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)

    base_key = f"{settings.scw_prefix}/{run_name}".strip("/") + "/"

    s3 = _build_s3_client()
    continuation_token: Optional[str] = None

    while True:
        kwargs = {"Bucket": settings.scw_bucket, "Prefix": base_key}
        if continuation_token:
            kwargs["ContinuationToken"] = continuation_token

        resp = s3.list_objects_v2(**kwargs)
        contents = resp.get("Contents", [])
        if not contents and not continuation_token:
            raise RuntimeError(
                f"No objects found under s3://{settings.scw_bucket}/{base_key} "
                f"(check MAPPER_MODEL_RUN_NAME / SCW_S3_PREFIX)"
            )

        for obj in contents:
            key = obj["Key"]
            if key.endswith("/"):
                continue

            rel = key[len(base_key) :]
            target_path = local_dir / rel
            target_path.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(settings.scw_bucket, key, str(target_path))

        if resp.get("IsTruncated"):
            continuation_token = resp.get("NextContinuationToken")
        else:
            break

    return local_dir


def _get_device() -> torch.device:
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("[Model] Using device: %s", _DEVICE)
    return _DEVICE


def load_model() -> None:
    global _MODEL, _TOKENIZER

    if _MODEL is not None and _TOKENIZER is not None:
        logger.info("[Model] Already loaded, skipping.")
        return

    logger.info(
        "[Model] Env snapshot: "
        f"MAPPER_MODEL_RUN_NAME={settings.mapper_model_run_name!r}, "
        f"MAPPER_MODEL_PATH={settings.mapper_model_path!r}, "
        f"MAPPER_MODEL_NAME={settings.mapper_model_name!r}"
    )

    if settings.mapper_model_run_name:
        model_base = _download_model_run_if_needed(settings.mapper_model_run_name)
        load_path = str(model_base)
    elif settings.mapper_model_path:
        load_path = settings.mapper_model_path
    elif settings.mapper_model_name:
        load_path = settings.mapper_model_name
    else:
        raise RuntimeError(
            "Set MAPPER_MODEL_RUN_NAME (preferred) or MAPPER_MODEL_PATH / MAPPER_MODEL_NAME"
        )

    # T5/FLAN support
    try:
        with (Path(load_path) / "config.json").open("r", encoding="utf-8") as f:
            cfg = json.load(f)
            model_name = cfg.get("_name_or_path", "")
    except Exception:
        model_name = load_path.lower()

    if "t5" in model_name or "flan" in model_name:
        tokenizer = T5Tokenizer.from_pretrained(load_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(load_path)

    if (
        tokenizer.pad_token_id is None
        and getattr(tokenizer, "eos_token_id", None) is not None
    ):
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSeq2SeqLM.from_pretrained(load_path)
    from app.services.neural import apply_update, adapter_file

    file = adapter_file(
        CACHE_ROOT, _build_s3_client, settings.scw_bucket, settings.scw_prefix
    )
    apply_update(model, file)
    logger.info("Loaded FLAN-T5 meeting adapter %s", file.stem)
    device = _get_device()
    model.to(device)
    model.eval()

    _MODEL = model
    _TOKENIZER = tokenizer

    logger.info("[Model] Loaded mapper model from %s", load_path)


def _try_parse_json(text: str) -> Any:
    t = text.strip()

    if t.startswith("```"):
        t = t.strip("`").strip()
        if t.lower().startswith("json"):
            t = t[4:].strip()

    try:
        return json.loads(t)
    except Exception:
        pass

    candidate = "{" + t.strip().strip(",") + "}"
    try:
        return json.loads(candidate)
    except Exception:
        logger.info("[Model] Prediction JSON parse failed", extra={"prediction": text})
        return None


def infer_mapping(
    intent: str, prompt: str, ref_date=None, max_new_tokens=128, context=None
):
    """Generate an operation and ordered slots. Calendar offsets are relative to ref_date."""
    from app.services.neural import decode, parse
    from time import perf_counter

    if _MODEL is None or _TOKENIZER is None:
        load_model()
    start = perf_counter()
    if len(prompt) > 4000 or len(_TOKENIZER.encode(prompt)) > 480:
        # Never execute from a cropped prompt. The prefix is only a hint for notes.
        snippet = _TOKENIZER.decode(
            _TOKENIZER.encode(prompt)[:420], skip_special_tokens=True
        )
        (raw,) = decode(
            _MODEL, _TOKENIZER, [f"{intent} | {context or '-'} | {snippet}"]
        )
        plan = parse(raw)
        if not plan or plan["operation"] != "notes":
            plan = None
    else:
        (raw,) = decode(_MODEL, _TOKENIZER, [f"{intent} | {context or '-'} | {prompt}"])
        plan = parse(raw)
    return raw, plan, perf_counter() - start
