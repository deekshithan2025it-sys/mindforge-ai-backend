"""Runtime settings, read from environment variables once per process."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from functools import lru_cache


# Local development database. Create it once; see README.md for the commands.
DEFAULT_DATABASE_URL = "postgresql+psycopg://mindforge:mindforge@localhost:5432/mindforge"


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
    )
