from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: SecretStr
    gemini_model: str = "gemini-3.5-flash-lite"
    temperature: float | None = None


def get_settings() -> Settings:
    """Load and validate application settings."""
    return Settings()
