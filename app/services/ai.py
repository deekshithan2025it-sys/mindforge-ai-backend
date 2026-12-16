"""Calls the AI chat service from the server, so the API key never reaches the browser.

Anthropic is used when ANTHROPIC_API_KEY is set. Otherwise, when NVIDIA_API_KEY is set, the
NVIDIA-hosted chat model is used, and an NVIDIA vision model when the messages contain images.
"""
from __future__ import annotations

import itertools
import json
import re
import time
from typing import Any, Callable, Iterator

import httpx

from ..config import get_settings

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
TIMEOUT_SECONDS = 90.0
# Some hosted models write their reasoning in <think> tags before the answer.
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class AIUnavailable(Exception):
    """AI is not configured on the server (no API key)."""


class AIError(Exception):
    """The AI service failed or returned something unexpected."""


def ai_enabled() -> bool:
    settings = get_settings()
    return bool(settings.anthropic_api_key or settings.nvidia_api_key)


def vision_enabled() -> bool:
    """Whether the AI can read images (screenshots, scanned pages): Anthropic, or an NVIDIA vision model."""
    settings = get_settings()
    return bool(settings.anthropic_api_key or settings.nvidia_api_key)


def complete(system: str, messages: list[dict[str, Any]], max_tokens: int) -> str:
    settings = get_settings()
    if settings.anthropic_api_key:
        return _complete_anthropic(system, messages, max_tokens)
    if settings.nvidia_api_key:
        return _complete_nvidia(system, messages, max_tokens)
    raise AIUnavailable("AI is not configured on the server.")


def _complete_anthropic(system: str, messages: list[dict[str, Any]], max_tokens: int) -> str:
    settings = get_settings()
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


def _openai_content(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """Turns Anthropic-style content (text and base64 image blocks) into the OpenAI format NVIDIA uses."""
    if isinstance(content, str):
        return content
    parts: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            parts.append({"type": "text", "text": str(block.get("text", ""))})
        elif block.get("type") == "image":
            source = block.get("source") or {}
            media = str(source.get("media_type", "image/jpeg"))
            parts.append({"type": "image_url", "image_url": {"url": f"data:{media};base64,{source.get('data', '')}"}})
    # Text-only content is sent as one string, which every model accepts.
    if all(p["type"] == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return parts


def _has_images(messages: list[dict[str, Any]]) -> bool:
    return any(
        isinstance(m.get("content"), list) and any(isinstance(b, dict) and b.get("type") == "image" for b in m["content"])
        for m in messages
    )


def _nvidia_chat(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chat: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    chat.extend({"role": m["role"], "content": _openai_content(m["content"])} for m in messages)
    return chat


def _models_for(messages: list[dict[str, Any]]) -> list[str]:
    """Vision models when the messages contain images, otherwise the chat models."""
    settings = get_settings()
    names = settings.nvidia_vision_model if _has_images(messages) else settings.nvidia_chat_model
    return [m.strip() for m in names.split(",") if m.strip()]


def _complete_nvidia(system: str, messages: list[dict[str, Any]], max_tokens: int) -> str:
    chat = _nvidia_chat(system, messages)
    models = _models_for(messages)
    now = time.monotonic()
    # Models that failed recently go last, so a model that is down does not slow every reply.
    order = sorted(models, key=lambda m: _failed_at.get(m, -SKIP_FAILED_SECONDS) > now - SKIP_FAILED_SECONDS)
    error: AIError | None = None
    for model in order:
        try:
            text = _call_nvidia_chat(model, chat, max_tokens)
        except AIError as exc:
            _failed_at[model] = time.monotonic()
            error = exc
            continue
        _failed_at.pop(model, None)
        return text
    raise error or AIError("No NVIDIA chat model is configured.")


# When each chat model last failed (process memory only).
_failed_at: dict[str, float] = {}
SKIP_FAILED_SECONDS = 300.0
# Per model: a chat reply normally takes a few seconds, so a long wait means the model is struggling.
# Long answers (whole lessons) get more time.
CHAT_TIMEOUT_SECONDS = 20.0
CHAT_TOKENS_PER_SECOND = 50.0


def _call_nvidia_chat(model: str, chat: list[dict[str, Any]], max_tokens: int) -> str:
    settings = get_settings()
    headers = {"Authorization": f"Bearer {settings.nvidia_api_key}", "Accept": "application/json"}
    body = {
        "model": model,
        "messages": chat,
        "max_tokens": max_tokens,
        "temperature": 0.4,
        # Hosted models may think privately before answering, and that thinking uses up max_tokens,
        # so a short limit can leave the answer empty. Answering directly is also much faster.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        response = httpx.post(NVIDIA_CHAT_URL, headers=headers, json=body, timeout=CHAT_TIMEOUT_SECONDS + max_tokens / CHAT_TOKENS_PER_SECOND)
    except httpx.HTTPError as exc:
        raise AIError("The AI service could not be reached.") from exc
    if response.status_code != 200:
        raise AIError(f"The AI service returned status {response.status_code}.")

    try:
        text = response.json()["choices"][0]["message"].get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise AIError("The AI service returned an unreadable response.") from exc
    text = THINK_BLOCK.sub("", text).strip()
    if not text:
        raise AIError("The AI service returned an empty answer.")
    return text


# ---- Streaming: the answer is sent to the browser piece by piece as the model writes it ----

def stream(system: str, messages: list[dict[str, Any]], max_tokens: int) -> Iterator[str]:
    """Connects to the model and returns an iterator of text pieces.

    Connection problems are raised here, before anything is sent to the browser, so the caller can
    still answer with an error status. Problems after the answer has started simply end the stream.
    """
    settings = get_settings()
    if settings.anthropic_api_key:
        return _stream_anthropic(system, messages, max_tokens)
    if settings.nvidia_api_key:
        return _stream_nvidia(system, messages, max_tokens)
    raise AIUnavailable("AI is not configured on the server.")


def _open(url: str, headers: dict[str, str], body: dict[str, Any], max_tokens: int) -> tuple[httpx.Client, httpx.Response]:
    timeout = httpx.Timeout(CHAT_TIMEOUT_SECONDS + max_tokens / CHAT_TOKENS_PER_SECOND, connect=10.0)
    client = httpx.Client(timeout=timeout)
    try:
        response = client.send(client.build_request("POST", url, headers=headers, json=body), stream=True)
    except httpx.HTTPError as exc:
        client.close()
        raise AIError("The AI service could not be reached.") from exc
    if response.status_code != 200:
        response.close()
        client.close()
        raise AIError(f"The AI service returned status {response.status_code}.")
    return client, response


def _sse_data(response: httpx.Response) -> Iterator[dict[str, Any]]:
    for line in response.iter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            event = json.loads(data)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def _pieces(client: httpx.Client, response: httpx.Response, pick: Callable[[dict[str, Any]], str]) -> Iterator[str]:
    try:
        for event in _sse_data(response):
            piece = pick(event)
            if piece:
                yield piece
    except httpx.HTTPError:
        return
    finally:
        response.close()
        client.close()


def _anthropic_piece(event: dict[str, Any]) -> str:
    delta = event.get("delta") if event.get("type") == "content_block_delta" else None
    return str(delta.get("text", "")) if isinstance(delta, dict) else ""


def _nvidia_piece(event: dict[str, Any]) -> str:
    try:
        return event["choices"][0]["delta"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""


def _stream_anthropic(system: str, messages: list[dict[str, Any]], max_tokens: int) -> Iterator[str]:
    settings = get_settings()
    headers = {"x-api-key": settings.anthropic_api_key, "anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}
    body = {"model": settings.anthropic_model, "max_tokens": max_tokens, "system": system, "messages": messages, "stream": True}
    client, response = _open(ANTHROPIC_URL, headers, body, max_tokens)
    return _pieces(client, response, _anthropic_piece)


def _stream_nvidia(system: str, messages: list[dict[str, Any]], max_tokens: int) -> Iterator[str]:
    settings = get_settings()
    chat = _nvidia_chat(system, messages)
    headers = {"Authorization": f"Bearer {settings.nvidia_api_key}", "Accept": "text/event-stream"}

    now = time.monotonic()
    order = sorted(_models_for(messages), key=lambda m: _failed_at.get(m, -SKIP_FAILED_SECONDS) > now - SKIP_FAILED_SECONDS)
    error: AIError | None = None
    for model in order:
        body = {
            "model": model,
            "messages": chat,
            "max_tokens": max_tokens,
            "temperature": 0.4,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            client, response = _open(NVIDIA_CHAT_URL, headers, body, max_tokens)
        except AIError as exc:
            _failed_at[model] = time.monotonic()
            error = exc
            continue
        # A model can accept the request and then send nothing (overloaded, or the stream breaks).
        # Wait for the first words, so an empty model is skipped like one that is down.
        pieces = _pieces(client, response, _nvidia_piece)
        first = next(pieces, None)
        if first is None:
            _failed_at[model] = time.monotonic()
            error = AIError("The AI service returned an empty answer.")
            continue
        _failed_at.pop(model, None)
        return itertools.chain([first], pieces)
    raise error or AIError("No NVIDIA chat model is configured.")
