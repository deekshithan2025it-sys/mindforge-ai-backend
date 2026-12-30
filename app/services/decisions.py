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
        f"Candidate answer: {text}\n"
        "The answer may be written in any language (for example Tamil, Hindi or French); judge what it says, not the language."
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


# Each criterion is asked as a yes/no choice. Asked for a 1-10 rating instead, the model splits its
# weight between "very weak" and "excellent", so averaging the ratings put correct work near 5/10.
# The yes/no choice is decisive (about 99% either way) and judged a labelled test set correctly.
GRADE_OPTIONS = {
    "yes": "Yes, the submission meets this criterion.",
    "no": "No, the submission does not meet this criterion.",
}


def _yes_probability(answer: Any) -> float:
    """The model's probability (0-1) that a criterion is met."""
    if not isinstance(answer, dict):
        raise AIError("The decision service returned an answer that could not be read.")
    probabilities = answer.get("probabilities")
    if isinstance(probabilities, dict) and isinstance(probabilities.get("yes"), (int, float)):
        return max(0.0, min(1.0, float(probabilities["yes"])))
    choice = answer.get("choice")
    if choice in GRADE_OPTIONS:
        return 1.0 if choice == "yes" else 0.0
    raise AIError("The decision service returned an answer that could not be read.")


def grade_submission(task_title: str, criteria: list[str], submission: str, fmt: str, run_output: str | None) -> dict[str, Any]:
    """Marks one text or code submission against its criteria with the decision model.

    Each criterion is met when the model says yes with at least even odds. The score (0-10) is ten
    times the average probability of yes, so work that meets every criterion scores 10.
    Screenshots are not supported here: the decision model takes text only.
    Raises AIUnavailable when the model is not configured, AIError when the call fails.
    """
    if fmt not in ("text", "code"):
        raise AIError("Only text and code submissions can be marked by the decision model.")
    if not decision_enabled():
        raise AIUnavailable("The decision model is not configured on the server.")

    kind = "The learner's code" if fmt == "code" else "The learner's written steps"
    output = f"\n\nOutput when the code was run:\n{run_output or '(no output)'}" if run_output is not None else ""
    state = (
        f"Task: {task_title}\n{kind}:\n{submission}{output}\n\n"
        "The submission may be written in any language (for example Tamil, Hindi or French); judge what it says, not the language."
    )
    questions: dict[str, Any] = {
        f"criterion_{i + 1}": {
            "type": "choice",
            "instructions": f"Does the submission meet this criterion? {criterion}",
            "criteria": GRADE_OPTIONS,
        }
        for i, criterion in enumerate(criteria)
    }
    data = decide(state, questions)
    answers = data.get("answers")
    if not isinstance(answers, dict):
        raise AIError("The decision service returned an unexpected response.")
    try:
        yes = [_yes_probability(answers[name]) for name in questions]
    except KeyError as exc:
        raise AIError("The decision service did not answer every criterion.") from exc

    met = [p >= 0.5 for p in yes]
    score = max(0, min(10, round(10 * sum(yes) / len(yes))))
    return {"score": score, "criteria": met, "feedback": f"{sum(met)} of {len(met)} criteria met."}


NO_PASSAGE = "none"
NO_PASSAGE_TEXT = "None of these passages answers the question; it is about something this lesson does not cover."


def pick_passage(question: str, lesson_title: str, passages: dict[str, str]) -> dict[str, Any]:
    """Asks the decision model which lesson passage best answers a student's question.

    Returns {"choice": passage id or "none", "probability": 0-1}. A "none" option is always offered,
    because without it the model must pick a passage even for questions the lesson does not cover.
    The model only chooses; it does not write text.
    """
    if NO_PASSAGE in passages:
        raise ValueError(f'"{NO_PASSAGE}" is reserved and cannot be used as a passage id.')
    if not decision_enabled():
        raise AIUnavailable("The decision model is not configured on the server.")

    state = f'A student studying the lesson "{lesson_title}" asked: {question}'
    questions = {
        "best_passage": {
            "type": "choice",
            "instructions": "Which lesson passage best answers the student's question? Choose none if no passage answers it.",
            "criteria": {**passages, NO_PASSAGE: NO_PASSAGE_TEXT},
        }
    }
    data = decide(state, questions)
    answer = (data.get("answers") or {}).get("best_passage")
    if not isinstance(answer, dict):
        raise AIError("The decision service returned an unexpected response.")
    choice = answer.get("choice")
    if choice not in passages and choice != NO_PASSAGE:
        raise AIError("The decision service chose a passage that was not offered.")
    probabilities = answer.get("probabilities") or {}
    probability = probabilities.get(choice)
    if not isinstance(probability, (int, float)) or isinstance(probability, bool):
        raise AIError("The decision service returned a probability that could not be read.")
    return {"choice": choice, "probability": float(probability)}
