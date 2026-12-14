"""Calls the Anthropic Messages API from the server, so the API key never reaches the browser."""
from __future__ import annotations

from typing import Any

import httpx

from ..config import get_settings

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
TIMEOUT_SECONDS = 90.0


class AIUnavailable(Exception):
    """AI is not configured on the server (no ANTHROPIC_API_KEY)."""


class AIError(Exception):
    """The AI service failed or returned something unexpected."""


def ai_enabled() -> bool:
    return bool(get_settings().anthropic_api_key)


def complete(system: str, messages: list[dict[str, Any]], max_tokens: int) -> str:
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise AIUnavailable("AI is not configured on the server.")

    headers = {
        "x-api-key": settings.anthropic_api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    body = {"model": settings.anthropic_model, "max_tokens": max_tokens, "system": system, "messages": messages}
    try:
        response = httpx.post(ANTHROPIC_URL, headers=headers, json=body, timeout=TIMEOUT_SECONDS)
    except httpx.HTTPError as exc:
        raise AIError("The AI service could not be reached.") from exc
    if response.status_code != 200:
        raise AIError(f"The AI service returned status {response.status_code}.")

    try:
        blocks = response.json().get("content", [])
    except ValueError as exc:
        raise AIError("The AI service returned an unreadable response.") from exc
    return "".join(block.get("text", "") for block in blocks if isinstance(block, dict)).strip()
