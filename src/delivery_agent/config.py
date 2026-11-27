"""Настройки агента. Все секреты — только из окружения (.env), в коде и в репозитории их нет."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # LLM (OpenRouter, OpenAI-совместимый API)
    openrouter_api_key: str = ""
    llm_base_url: str = "https://openrouter.ai/api/v1"
    model_fast: str = "anthropic/claude-haiku-5.5"  # квалификация, классификация, тексты
    model_strong: str = "anthropic/claude-sonnet-5.5"  # ревью кода
    model_fallback: str = "openai/gpt-5.6-luna"  # другой провайдер на случай сбоя основного
    model_embed: str = "openai/text-embedding-3-small"
    llm_timeout_s: float = 90.0
    llm_max_retries: int = 3
    usd_rub: float = 95.0  # курс для пересчёта стоимости в рубли на дашборде

    # Telegram
    telegram_bot_token: str = ""
    lead_chat_id: int | None = None  # куда уходят пакеты на подтверждение; пусто — в чат автора (демо)
    reviewer_chat_id: int | None = None  # куда уходит бриф ревьюеру; пусто — в чат автора (демо)
    demo_mode: bool = True  # разрешает /role для показа всех ролей одним человеком
    telegram_proxy: str = ""  # http:// или socks5:// прокси до api.telegram.org; пусто — HTTPS_PROXY из окружения

    # GitHub (песочница вместо Битрикс24 и GitLab)
    github_token: str = ""
    github_repo: str = "v0ropaev/ai-delivery-sandbox"  # единственный репозиторий, с которым агенту можно работать
    github_api: str = "https://api.github.com"
    # Минимально достаточный контекст ревью: правила репозитория и схема данных (без схемы модель гадает о полях)
    review_context_paths: str = "CLAUDE.md,migrations/0001_init.sql"

    dor_votes: int = 1  # self-consistency для проверки DoR: число независимых проверок (1 — без голосования)

    # Ограничения агента (Termination conditions из лекции 3)
    max_clarification_rounds: int = 3
    max_review_cycles: int = 3
    pr_size_soft: int = 200
    pr_size_limit: int = 500
    pr_size_hard: int = 1000
    max_diff_chars: int = 60_000

    db_path: Path = Field(default=ROOT / "data" / "agent.db")
    kb_dir: Path = Field(default=ROOT / "data" / "kb")
    prompt_version: str = "v1.2"


@lru_cache
def get_settings() -> Settings:
    return Settings()
