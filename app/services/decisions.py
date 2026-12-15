"""Calls the NVIDIA decision API from the server, so its API key never reaches the browser."""
from __future__ import annotations

from typing import Any

import httpx

from ..config import get_settings
from .ai import AIError, AIUnavailable

DECISIONS_URL = "https://integrate.api.nvidia.com/v1/decisions"
TIMEOUT_SECONDS = 30.0


def decision_enabled() -> bool:
    return bool(get_settings().nvidia_api_key)


def decide(state: str, questions: dict[str, Any]) -> dict[str, Any]:
    settings = get_settings()
    if not settings.nvidia_api_key:
        raise AIUnavailable("The decision model is not configured on the server.")

    body = {"model": settings.nvidia_decision_model, "state": state, "questions": questions}
    headers = {"Authorization": f"Bearer {settings.nvidia_api_key}"}
    try:
        response = httpx.post(DECISIONS_URL, headers=headers, json=body, timeout=TIMEOUT_SECONDS)
    except httpx.HTTPError as exc:
        raise AIError("The decision service could not be reached.") from exc
    if response.status_code != 200:
        raise AIError(f"The decision service returned status {response.status_code}.")

    try:
        data = response.json()
    except ValueError as exc:
        raise AIError("The decision service returned an unreadable response.") from exc
    if not isinstance(data, dict):
        raise AIError("The decision service returned an unexpected response.")
    return data
