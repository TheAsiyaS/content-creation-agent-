"""
config.py - every setting the agent needs, read from environment variables.

Why: secrets (API keys, SMTP password) must never live in code or in git.
We read them from a `.env` file locally and from real env vars in Docker/cloud.
Every "tune me" number from the n8n Code nodes also lives here, so you can
change behaviour without touching logic.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()  # reads .env in the current folder if it exists (no-op otherwise)


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


# The same 5 feeds as the n8n workflow.
DEFAULT_FEEDS = [
    "https://news.google.com/rss/search?q=%28%22agentic+AI%22+OR+%22AI+agents%22+OR+%22multi-agent+systems%22+OR+%22LLM%22+OR+%22LangGraph%22+OR+%22Model+Context+Protocol%22%29+when%3A7d&hl=en-US&gl=US&ceid=US%3Aen",
    "https://huggingface.co/blog/feed.xml",
    "https://blog.langchain.com/rss/",
    "https://rss.arxiv.org/rss/cs.MA",
    "https://openai.com/news/rss.xml",
]


@dataclass
class Settings:
    # --- LLM provider (swappable) ---
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "gemini"))
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-4o-mini"))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL"))  # for Groq/Ollama/OpenRouter

    # --- Feeds ---
    feeds: list[str] = field(
        default_factory=lambda: [u for u in _env("FEEDS").split(",") if u] or DEFAULT_FEEDS
    )

    # --- Memory ---
    db_path: str = field(default_factory=lambda: _env("DB_PATH", "data/content_agent.db"))

    # --- Email (human approval + alerts) ---
    smtp_host: str = field(default_factory=lambda: _env("SMTP_HOST", "smtp.gmail.com"))
    smtp_port: int = field(default_factory=lambda: int(_env("SMTP_PORT", "587")))
    smtp_user: str = field(default_factory=lambda: _env("SMTP_USER"))
    smtp_password: str = field(default_factory=lambda: _env("SMTP_PASSWORD"))
    email_to: str = field(default_factory=lambda: _env("EMAIL_TO"))

    # --- Schedule ---
    run_hour: int = field(default_factory=lambda: int(_env("RUN_HOUR", "7")))
    timezone: str = field(default_factory=lambda: _env("TZ", "Asia/Kolkata"))

    # --- Ranking knobs (same values as the n8n Code nodes) ---
    keep_top: int = 12               # candidates sent to the LLM judge
    half_life_days: float = 3.0      # recency score halves every 3 days
    judge_share: float = 0.8         # final = 80% judge + 20% code pre-score
    min_final: float = field(default_factory=lambda: float(_env("MIN_FINAL", "0.60")))
    min_educational: int = 3
    min_novelty: int = 3
    duplicate_threshold: float = 0.5  # Jaccard overlap that counts as "same topic"
    max_agent_steps: int = 5          # research agent tool-calling budget


def get_settings() -> Settings:
    return Settings()
