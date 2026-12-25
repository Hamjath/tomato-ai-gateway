from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Gateway"
    app_env: str = "dev"
    log_level: str = "INFO"

    default_provider: str = "gemini"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    openrouter_api_key: str | None = None
    openrouter_model: str = "openrouter/free"

    request_timeout_seconds: float = 30.0
    enable_eval_hooks: bool = False
    database_url: str
    admin_token: str | None = None
    embedding_provider: str = "local"
    embedding_model: str = "text-embedding-3-small"
    semantic_cache_enabled: bool = True
    semantic_cache_ttl_seconds: int = Field(default=300, gt=0)
    semantic_cache_threshold: float = Field(default=0.98, ge=0.0, le=1.0)
    trace_queue_size: int = Field(default=10000, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()