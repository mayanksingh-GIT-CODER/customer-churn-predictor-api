"""Environment-backed settings."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Service settings with safe defaults."""

    model_config = SettingsConfigDict(env_prefix="CHURN_", env_file=".env", extra="ignore")
    model_path: Path = Path("artifacts/model.joblib")
    log_level: str = "INFO"
    allowed_origins: list[str] = []


@lru_cache
def get_settings() -> Settings:
    return Settings()
