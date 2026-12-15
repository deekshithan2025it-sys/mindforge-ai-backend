"""Calls the NVIDIA decision API from the server, so its API key never reaches the browser."""
from __future__ import annotations

from typing import Any

import httpx

from ..config import get_settings
from .ai import AIError, AIUnavailable

# /v1/systemone takes {state, questions: {name: {...}}}, the body shape used below.
DECISIONS_URL = "https://integrate.api.nvidia.com/v1/systemone"
SCORE_LABELS = [str(n) for n in range(1, 11)]  # 1 = very weak, 10 = excellent
TIMEOUT_SECONDS = 120.0  # The hosted model takes about 35 seconds per call.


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


def _rating(answer: Any) -> int:
    """Turns a score answer (weighted index 0-9) into a 1-10 rating."""
    value = answer.get("score") if isinstance(answer, dict) else None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise AIError("The decision service returned a score that could not be read.")
    return max(1, min(10, round(float(value)) + 1))


def score_answer(question: dict[str, Any], text: str) -> dict[str, Any] | None:
    """Scores one interview answer with the decision model.

    Returns None when the model is not configured. Raises AIError when the call fails
    or the reply cannot be read, so the caller can fall back to the mock scorer.
    """
    if not decision_enabled():
        return None
    is_technical = question.get("category") == "technical"
    model_answer = str(question.get("modelAnswer", ""))
    state = (
        f"Interview question: {question.get('text', '')}\n"
        f"Reference answer: {model_answer}\n"
        f"Candidate answer: {text}"
    )
    questions: dict[str, Any] = {
        "relevance": {"type": "score", "instructions": "How well the candidate answer addresses the question.", "criteria": SCORE_LABELS},
        "completeness": {"type": "score", "instructions": "How completely the candidate answer covers the reference answer.", "criteria": SCORE_LABELS},
        "clarity": {"type": "score", "instructions": "How clear and well organised the candidate answer is.", "criteria": SCORE_LABELS},
    }
    if is_technical:
        questions["accuracy"] = {"type": "score", "instructions": "How technically correct the candidate answer is.", "criteria": SCORE_LABELS}

    data = decide(state, questions)
    answers = data.get("answers")
    if not isinstance(answers, dict):
        raise AIError("The decision service returned an unexpected response.")
    try:
        ratings = {name: _rating(answers[name]) for name in questions}
    except KeyError as exc:
        raise AIError("The decision service did not answer every question.") from exc

    scores = list(ratings.values())
    return {
        "relevance": ratings["relevance"],
        "accuracy": ratings.get("accuracy"),
        "completeness": ratings["completeness"],
        "clarity": ratings["clarity"],
        "overall": round(sum(scores) / len(scores)),
        "strengths": [],
        "missingConcepts": [],
        "suggestions": [],
        "strongerExample": model_answer,
    }


GRADE_PASS_RATING = 6  # A criterion counts as met when the model rates it at least this (1-10).


def grade_submission(task_title: str, criteria: list[str], submission: str, fmt: str, run_output: str | None) -> dict[str, Any]:
    """Marks one text or code submission against its criteria with the decision model.

    Screenshots are not supported here: the decision model takes text only.
    Raises AIUnavailable when the model is not configured, AIError when the call fails.
    """
    if fmt not in ("text", "code"):
        raise AIError("Only text and code submissions can be marked by the decision model.")
    if not decision_enabled():
        raise AIUnavailable("The decision model is not configured on the server.")

    kind = "The learner's code" if fmt == "code" else "The learner's written steps"
    output = f"\n\nOutput when the code was run:\n{run_output or '(no output)'}" if run_output is not None else ""
    state = f"Task: {task_title}\n{kind}:\n{submission}{output}"
    questions: dict[str, Any] = {
        f"criterion_{i + 1}": {
            "type": "score",
            "instructions": f"Does the submission meet this passing criterion? {criterion}",
            "criteria": SCORE_LABELS,
        }
        for i, criterion in enumerate(criteria)
    }
    data = decide(state, questions)
    answers = data.get("answers")
    if not isinstance(answers, dict):
        raise AIError("The decision service returned an unexpected response.")
    try:
        ratings = [_rating(answers[name]) for name in questions]
    except KeyError as exc:
        raise AIError("The decision service did not answer every criterion.") from exc

    met = [rating >= GRADE_PASS_RATING for rating in ratings]
    score = max(0, min(10, round(sum(ratings) / len(ratings)) - 1))
    return {"score": score, "criteria": met, "feedback": f"{sum(met)} of {len(met)} criteria met."}
