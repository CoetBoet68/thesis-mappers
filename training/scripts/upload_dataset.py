import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import Json

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "initial_dataset"
SCHEMA_PATH = BASE_DIR / "sql" / "schema.sql"


def get_conn():
    load_dotenv()
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST"),
        port=os.getenv("POSTGRES_PORT"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
    )
    conn.autocommit = True
    return conn


def ensure_tables(conn):
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"schema.sql not found at {SCHEMA_PATH}")

    with SCHEMA_PATH.open(encoding="utf-8") as f:
        schema_sql = f.read()

    with conn.cursor() as cur:
        cur.execute(schema_sql)

    print(f"[OK] Ensured mapper_training table exists using {SCHEMA_PATH}")


def upload_dataset(conn, version: str, source_prefix: str = "initial_csv"):
    csv_filename = f"initial_dataset_{version}.csv"
    csv_path = DATASET_DIR / csv_filename
    source = f"{source_prefix}_{version}"

    if not csv_path.exists():
        print(f"[ERROR] CSV not found: {csv_path}")
        return

    with conn.cursor() as cur, csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

        if not rows:
            print(f"[INFO] No rows in {csv_path}, nothing to insert.")
            return

        inserted = 0
        for row in rows:
            ref_date = row.get("ref_date")
            intent = row.get("intent")
            prompt = row.get("prompt")
            target_raw = row.get("target_json")

            if not ref_date or not intent or not prompt or not target_raw:
                print(f"[WARN] Skipping row with missing data in {csv_path}: {row}")
                continue

            try:
                target = json.loads(target_raw)
            except json.JSONDecodeError as e:
                print(f"[ERROR] Invalid JSON in {csv_path}: {e} --  {target_raw}")
                continue

            cur.execute(
                """
                INSERT INTO mapper_training (ref_date, intent, prompt, target, source)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (ref_date, intent, prompt, Json(target), source),
            )
            inserted += 1

        print(f"[OK] Inserted {inserted} rows into mapper_training from {csv_path}")


def main():
    version = input("Dataset version (e.g. v1) [v1]: ").strip() or "v1"

    conn = get_conn()
    try:
        ensure_tables(conn)
        upload_dataset(conn, version)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
