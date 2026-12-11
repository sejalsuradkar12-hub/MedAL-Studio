"""Application configuration loaded from environment variables and .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "MedAL Studio"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_PREFIX: str = "/api/v1"

    SECRET_KEY: str = "medal-studio-dev-secret-change-in-production-64char-key-minimum"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 720
    ALGORITHM: str = "HS256"

    DATABASE_URL: str = "postgresql+psycopg2://medal_user:medal_pass@127.0.0.1:5433/medal_studio"

    REDIS_ENABLED: bool = False
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"

    STORAGE_BACKEND: str = "local"
    LOCAL_STORAGE_PATH: str = str(ROOT_DIR / "storage")
    S3_ENDPOINT_URL: str = "http://localhost:9000"
    S3_ACCESS_KEY: str = "minioadmin"
    S3_SECRET_KEY: str = "minioadmin"
    S3_BUCKET_NAME: str = "medal-studio"

    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    DEFAULT_BACKBONE: str = "resnet18"
    ML_DEVICE: str = "auto"
    DEFAULT_IMAGE_SIZE: int = 128
    DEFAULT_INITIAL_LABEL_PERCENT: float = 20.0
    DEFAULT_VALIDATION_SPLIT: float = 0.15
    DEFAULT_TEST_SPLIT: float = 0.15
    DEFAULT_CURRENCY: str = "INR"
    DEFAULT_DOCTOR_HOURLY_RATE_INR: float = 2500.0
    DEFAULT_MANUAL_SECONDS_PER_IMAGE: float = 45.0
    DEFAULT_COMPUTE_COST_PER_HOUR_INR: float = 120.0

    SEED_DEMO_USERS: bool = True

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def storage_root(self) -> Path:
        p = Path(self.LOCAL_STORAGE_PATH)
        if not p.is_absolute():
            p = ROOT_DIR / p
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()
