"""Runtime settings, read from environment variables once per process."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# backend/.env holds local settings. Real environment variables (set by the host or the
# test setup) always win over the file, so production and tests are not affected.
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)


# Local development database. Create it once; see README.md for the commands.
DEFAULT_DATABASE_URL = "postgresql+psycopg://mindforge:mindforge@localhost:5432/mindforge"
DEFAULT_AI_MODEL = "claude-sonnet-5-5"
DEFAULT_NVIDIA_MODEL = "perplexity-ai/pplx-decider-v1.3"
# NVIDIA-hosted chat models, used for the teacher and lessons when there is no Anthropic key.
# Comma-separated: the first is tried first, the others are backups if it is down.
# Nemotron Ultra is the largest and slowest, so it is the last backup.
DEFAULT_NVIDIA_CHAT_MODEL = "qwen/qwen4-35b-a3b,minimaxai/minimax-m3.1-flash,nvidia/nemotron-3-ultra-550b-a55b"
# NVIDIA-hosted models that can read images (screenshots, scanned pages), tried in order.
DEFAULT_NVIDIA_VISION_MODEL = "qwen/qwen4-35b-a3b,nvidia/nemotron-3.5-super-vl-120b-a12b"
# NVIDIA embedding model for retrieval (RAG). It is multilingual, so a question in Tamil finds English lessons.
DEFAULT_NVIDIA_EMBED_MODEL = "nvidia/nemotron-3.5-embed-8b"
DEFAULT_EMBED_DIMENSIONS = 1024


def _split_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _database_url(value: str) -> str:
    # Hosting services give PostgreSQL addresses as postgres://; SQLAlchemy needs the driver named.
    if value.startswith("postgres://"):
        return "postgresql+psycopg://" + value[len("postgres://"):]
    return value


@dataclass(frozen=True)
class Settings:
    environment: str
    database_url: str
    jwt_secret: str
    jwt_algorithm: str
    token_minutes: int
    cors_origins: tuple[str, ...]
    # Empty means AI features are off and the app uses its built-in offline behaviour.
    anthropic_api_key: str
    anthropic_model: str
    # NVIDIA decision model, used to check whether a proposed action is safe. Empty means off.
    nvidia_api_key: str
    nvidia_decision_model: str
    nvidia_chat_model: str
    nvidia_vision_model: str
    nvidia_embed_model: str = DEFAULT_NVIDIA_EMBED_MODEL
    embed_dimensions: int = DEFAULT_EMBED_DIMENSIONS


@lru_cache
def get_settings() -> Settings:
    environment = os.getenv("APP_ENV", "development")
    secret = os.getenv("JWT_SECRET", "")
    if not secret:
        if environment == "production":
            raise RuntimeError("JWT_SECRET must be set when APP_ENV=production")
        # Development only: a random key per process, so tokens do not survive a restart.
        secret = secrets.token_urlsafe(48)
    return Settings(
        environment=environment,
        database_url=_database_url(os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)),
        jwt_secret=secret,
        jwt_algorithm="HS256",
        token_minutes=int(os.getenv("TOKEN_MINUTES", str(60 * 24 * 7))),
        cors_origins=_split_csv(os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", DEFAULT_AI_MODEL).strip() or DEFAULT_AI_MODEL,
        nvidia_api_key=os.getenv("NVIDIA_API_KEY", "").strip(),
        nvidia_decision_model=os.getenv("NVIDIA_DECISION_MODEL", DEFAULT_NVIDIA_MODEL).strip() or DEFAULT_NVIDIA_MODEL,
        nvidia_chat_model=os.getenv("NVIDIA_CHAT_MODEL", DEFAULT_NVIDIA_CHAT_MODEL).strip() or DEFAULT_NVIDIA_CHAT_MODEL,
        nvidia_vision_model=os.getenv("NVIDIA_VISION_MODEL", DEFAULT_NVIDIA_VISION_MODEL).strip() or DEFAULT_NVIDIA_VISION_MODEL,
        nvidia_embed_model=os.getenv("NVIDIA_EMBED_MODEL", DEFAULT_NVIDIA_EMBED_MODEL).strip() or DEFAULT_NVIDIA_EMBED_MODEL,
        embed_dimensions=int(os.getenv("EMBED_DIMENSIONS", str(DEFAULT_EMBED_DIMENSIONS))),
    )
