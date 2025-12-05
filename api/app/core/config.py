from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(override=True)


@dataclass
class Settings:
    api_key: str | None

    db_host: str
    db_port: int
    db_user: str
    db_password: str
    db_name: str

    scw_endpoint: str | None
    scw_region: str
    scw_access_key: str | None
    scw_secret_key: str | None
    scw_bucket: str | None
    scw_prefix: str

    mapper_model_run_name: str | None
    mapper_model_path: str | None
    mapper_model_name: str | None

    model_cache_dir: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            api_key=os.getenv("API_KEY") or None,
            db_host=os.getenv("DB_HOST", "localhost"),
            db_port=int(os.getenv("DB_PORT", "5432")),
            db_user=os.getenv("DB_USER", "postgres"),
            db_password=os.getenv("DB_PASSWORD", "postgres"),
            db_name=os.getenv("DB_NAME", "postgres"),
            scw_endpoint=os.getenv("SCW_S3_ENDPOINT") or None,
            scw_region=os.getenv("SCW_S3_REGION", "pl-waw"),
            scw_access_key=os.getenv("SCW_S3_ACCESS_KEY") or None,
            scw_secret_key=os.getenv("SCW_S3_SECRET_KEY") or None,
            scw_bucket=os.getenv("SCW_S3_BUCKET") or None,
            scw_prefix=os.getenv("SCW_S3_PREFIX", "mappers").strip("/"),
            mapper_model_run_name=os.getenv("MAPPER_MODEL_RUN_NAME") or None,
            mapper_model_path=os.getenv("MAPPER_MODEL_PATH") or None,
            mapper_model_name=os.getenv("MAPPER_MODEL_NAME") or None,
            model_cache_dir=os.getenv("MODEL_CACHE_DIR", "/models"),
        )


settings = Settings.from_env()
