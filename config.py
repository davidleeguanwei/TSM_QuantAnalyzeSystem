"""Application configuration loaded from environment variables via pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Centralized environment settings for the Submartingale Screener."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings
    GEMINI_API_KEY: Optional[str] = Field(
        default=None,
        description="Google Gemini API key used by LiteLLM / LangGraph.",
    )
    DEFAULT_LLM_MODEL: str = Field(
        default="gemini/gemini-3.5-flash-lite",
        description="Default LiteLLM model identifier.",
    )
    LLM_REASONING_EFFORT: str = Field(
        default="low",
        description="LLM reasoning effort level ('low', 'medium', 'high').",
    )

    # Search & market data settings
    TAVILY_API_KEY: Optional[str] = Field(
        default=None,
        description="Tavily Search API key for F_t news and earnings retrieval.",
    )
    FINMIND_TOKEN: Optional[str] = Field(
        default=None,
        description="FinMind API token for Taiwan stock market and chip data.",
    )

    # Notification settings
    TELEGRAM_BOT_TOKEN: Optional[str] = Field(
        default=None,
        description="Telegram Bot API token for daily alert delivery.",
    )
    TELEGRAM_CHAT_ID: Optional[str] = Field(
        default=None,
        description="Target Telegram chat ID for daily alerts.",
    )
    LINE_CHANNEL_ACCESS_TOKEN: Optional[str] = Field(
        default=None,
        description="Line Messaging API Channel Access Token.",
    )
    LINE_USER_ID: Optional[str] = Field(
        default=None,
        description="Target Line user or group ID for Push Message alerts.",
    )
    APP_PUBLIC_URL: Optional[str] = Field(
        default=None,
        description="Public URL of the deployed Streamlit dashboard (e.g. https://quant.example.com) for clickable mobile notification links.",
    )

    # Project paths
    CACHE_DIR: Path = Field(
        default=BASE_DIR / ".cache" / "market_data",
        description="Local cache directory for fetched market data.",
    )
    REPORTS_DIR: Path = Field(
        default=BASE_DIR / "data" / "reports",
        description="Directory for generated screening reports.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
