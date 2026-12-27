from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Tuple, Dict

import boto3
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, T5Tokenizer

from app.core.config import settings
from app.services.prompts import build_instruction
from app.services.jira import map_jira

import logging

logger = logging.getLogger("mapper.model")

_MODEL: Optional[torch.nn.Module] = None
_TOKENIZER = None
_DEVICE: Optional[torch.device] = None

CACHE_ROOT = Path(settings.model_cache_dir)


def _build_s3_client():
    if not (settings.scw_endpoint and settings.scw_access_key and settings.scw_secret_key):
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

    if tokenizer.pad_token_id is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSeq2SeqLM.from_pretrained(load_path)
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
    intent: str,
    prompt: str,
    ref_date: Optional[str] = None,
    max_new_tokens: int = 256,
) -> Tuple[str, Any, float]:
    """
    Returns (raw_output_str, parsed_json_or_none, latency_seconds)
    """
    from time import perf_counter, time

    if intent in {"jira_context", "jira_action"}:
        start = perf_counter()
        mapping = map_jira(intent, prompt, ref_date)
        return json.dumps(mapping, ensure_ascii=False), mapping, perf_counter() - start

    if _MODEL is None or _TOKENIZER is None:
        load_model()

    assert _MODEL is not None and _TOKENIZER is not None

    device = _get_device()

    instruction = build_instruction(intent, prompt, ref_date)
    enc = _TOKENIZER(
        [instruction],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    start = time()
    with torch.no_grad():
        gen_ids = _MODEL.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc.get("attention_mask"),
            max_length=128 + max_new_tokens,
            num_beams=1,
        )
    end = time()

    raw = _TOKENIZER.batch_decode(gen_ids, skip_special_tokens=True)[0]
    parsed = _try_parse_json(raw)
    latency = end - start
    return raw, parsed, latency
