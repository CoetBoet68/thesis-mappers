#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
from typing import List

import boto3
import psycopg2
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]


def load_env():
    load_dotenv()


def get_pg_conn():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
    )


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


def clear_pg_by_source():
    conn = get_pg_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT source FROM mapper_training ORDER BY source")
            rows = cur.fetchall()
        sources = [r[0] for r in rows if r[0] is not None]
        if not sources:
            print("No sources found in mapper_training.")
            return

        print("Available sources in mapper_training:")
        for idx, s in enumerate(sources, start=1):
            print(f"  {idx:2d}) {s}")

        raw = input(
            "Enter exact source value to delete rows for "
            "(e.g. initial_csv_v2), or number from list: "
        ).strip()

        if not raw:
            print("Aborted.")
            return

        if raw.isdigit():
            idx = int(raw)
            if idx < 1 or idx > len(sources):
                print("Invalid selection.")
                return
            source = sources[idx - 1]
        else:
            source = raw

        confirm = input(
            f"Drop ALL rows with source='{source}' from mapper_training? [y/N]: "
        ).strip().lower()
        if confirm != "y":
            print("Aborted.")
            return

        with conn.cursor() as cur:
            cur.execute("DELETE FROM mapper_training WHERE source = %s", (source,))
            deleted = cur.rowcount
        conn.commit()
        print(f"Deleted {deleted} rows with source='{source}'.")
    finally:
        conn.close()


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
            name = key[len(base_prefix) :].rstrip("/")
            if name:
                runs.add(name)
    return sorted(runs)


def clear_s3_model():
    client = get_s3_client()
    bucket = os.getenv("SCW_S3_BUCKET")
    prefix = os.getenv("SCW_S3_PREFIX", "").rstrip("/")

    runs = list_s3_runs(client)
    if not runs:
        print("No model prefixes found in S3.")
        return

    print("Available model runs in S3:")
    for idx, r in enumerate(runs, start=1):
        print(f"  {idx:2d}) {r}")

    raw = input("Select model number to DELETE: ").strip()
    if not raw.isdigit():
        print("Aborted.")
        return

    idx = int(raw)
    if idx < 1 or idx > len(runs):
        print("Invalid selection.")
        return
    run_name = runs[idx - 1]

    confirm = input(
        f"DELETE all objects for run '{run_name}' from S3? This cannot be undone. [y/N]: "
    ).strip().lower()
    if confirm != "y":
        print("Aborted.")
        return

    base_prefix = f"{prefix}/{run_name}" if prefix else run_name

    to_delete = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=base_prefix):
        for obj in page.get("Contents", []):
            to_delete.append({"Key": obj["Key"]})

    if not to_delete:
        print("No objects found for that run.")
        return

    for i in range(0, len(to_delete), 1000):
        chunk = {"Objects": to_delete[i : i + 1000]}
        client.delete_objects(Bucket=bucket, Delete=chunk)

    print(f"Deleted {len(to_delete)} objects for run '{run_name}'.")


def main():
    load_env()
    print("What do you want to clear?")
    print("  1) PostgreSQL mapper_training rows by source")
    print("  2) Scaleway S3 model run")
    choice = input("Select option [1/2]: ").strip()

    if choice == "1":
        clear_pg_by_source()
    elif choice == "2":
        clear_s3_model()
    else:
        print("Aborted.")


if __name__ == "__main__":
    main()
