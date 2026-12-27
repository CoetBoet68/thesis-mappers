from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value or not value.strip():
        raise RuntimeError(f"Missing required setting: {name}")
    return value


@dataclass(repr=False)
class Settings:
    api_key: str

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
            api_key=_required("API_KEY"),
            db_host=_required("DB_HOST"),
            db_port=int(os.getenv("DB_PORT", "5432")),
            db_user=_required("DB_USER"),
            db_password=_required("DB_PASSWORD"),
            db_name=_required("DB_NAME"),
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
