#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import boto3
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
TRAINED_DIR = BASE_DIR / "trained_models"


def load_env():
    load_dotenv()


def get_s3_client():
    endpoint = os.getenv("SCW_S3_ENDPOINT")
    region = os.getenv("SCW_S3_REGION")
    access_key = os.getenv("SCW_S3_ACCESS_KEY")
    secret_key = os.getenv("SCW_S3_SECRET_KEY")

    if not endpoint or not access_key or not secret_key:
        raise SystemExit(
            "S3 environment not fully configured. "
            "Need SCW_S3_ENDPOINT, SCW_S3_ACCESS_KEY, SCW_S3_SECRET_KEY."
        )

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
    )


def list_s3_runs(client) -> List[str]:
    bucket = os.getenv("SCW_S3_BUCKET")
    prefix = os.getenv("SCW_S3_PREFIX", "").rstrip("/")

    if not bucket:
        raise SystemExit("SCW_S3_BUCKET not set.")

    base_prefix = f"{prefix}/" if prefix else ""
    paginator = client.get_paginator("list_objects_v2")

    runs = set()
    for page in paginator.paginate(
        Bucket=bucket, Prefix=base_prefix, Delimiter="/"
    ):
        for cp in page.get("CommonPrefixes", []):
            key = cp["Prefix"]
            # strip base_prefix and trailing slash
            name = key[len(base_prefix) :].rstrip("/")
            if name:
                runs.add(name)

    return sorted(runs)


def fetch_metrics_for_run(client, run_name: str) -> Tuple[Optional[Dict], Optional[Dict]]:
    bucket = os.getenv("SCW_S3_BUCKET")
    prefix = os.getenv("SCW_S3_PREFIX", "").rstrip("/")
    base_prefix = f"{prefix}/{run_name}" if prefix else run_name

    metrics_key = f"{base_prefix}/report/metrics.json"
    intent_metrics_key = f"{base_prefix}/report/intent_metrics.json"

    def _get_json(key: str) -> Optional[Dict]:
        try:
            obj = client.get_object(Bucket=bucket, Key=key)
        except client.exceptions.NoSuchKey:
            return None
        data = obj["Body"].read().decode("utf-8")
        return json.loads(data)

    return _get_json(metrics_key), _get_json(intent_metrics_key)


def main():
    load_env()
    client = get_s3_client()

    runs = list_s3_runs(client)
    if not runs:
        print("No models found in Scaleway bucket.")
        return

    print("Available remote models:")
    for i, r in enumerate(runs, start=1):
        print(f"  {i:2d}) {r}")
    print()

    rows = []
    for run in runs:
        metrics, intent_metrics = fetch_metrics_for_run(client, run)
        if not metrics:
            rows.append((run, None, None, None, None))
            continue

        exact = metrics.get("validation_exact_match")
        endpoint_acc = metrics.get("validation_endpoint_accuracy")
        field_acc = metrics.get("validation_field_accuracy")
        json_rate = metrics.get("validation_json_parse_rate")
        rows.append((run, exact, endpoint_acc, field_acc, json_rate))

    print("Summary (remote, per run):")
    header = (
        f"{'RUN':40s}  {'Exact':>7s}  {'Endpoint':>9s}  "
        f"{'Field':>7s}  {'JSON_OK':>7s}"
    )
    print(header)
    print("-" * len(header))
    for run, exact, endpoint_acc, field_acc, json_rate in rows:
        def fmt(x):
            return f"{x:0.3f}" if isinstance(x, (int, float)) else "   n/a"

        print(
            f"{run:40.40s}  {fmt(exact):>7s}  {fmt(endpoint_acc):>9s}  "
            f"{fmt(field_acc):>7s}  {fmt(json_rate):>7s}"
        )

    print("\nUse these run names when you want to download or compare models.")


if __name__ == "__main__":
    main()
