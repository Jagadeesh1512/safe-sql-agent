from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "sqlite:///./data/fleet_telemetry.db"
    llm_provider: Literal["huggingface", "litellm"] = "huggingface"
    llm_model: str = "Qwen/Qwen2.5-72B-Instruct"

    hf_token: str | None = None
    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    openai_api_key: str | None = None

    max_rows: int = 100
    query_timeout_seconds: float = 3.0
    upload_max_mb: int = 50
    session_ttl_minutes: int = 60
    session_root_dir: str = "./tmp_sessions"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
