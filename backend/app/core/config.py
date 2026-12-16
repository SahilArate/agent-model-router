from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Environment variable that holds each provider's API key.
API_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "agent-model-router"
    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    # Id of a catalog model to use as the dedicated judge. Empty means pick one automatically.
    judge_model: str | None = None
    # Extra browser origins allowed to call the API, comma separated (the deployed dashboard).
    cors_origins: str = ""

    # OpenAI-compatible gateway (POST /v1/chat/completions).
    # "mock" uses free simulated models; "live" spends real money on real providers.
    gateway_mode: Literal["mock", "live"] = "mock"
    # Clients send this as their OpenAI API key (Authorization: Bearer ...). Live mode requires it.
    gateway_api_key: SecretStr | None = None
    # Hard limits for one gateway request, so a single call can never run away.
    gateway_max_cost_usd: float = Field(default=0.10, gt=0)
    gateway_max_calls: int = Field(default=10, ge=1, le=50)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]

    @property
    def configured_providers(self) -> list[str]:
        keys = {
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
            "gemini": self.gemini_api_key,
            "groq": self.groq_api_key,
        }
        return [name for name, key in keys.items() if key is not None]


@lru_cache
def get_settings() -> Settings:
    return Settings()