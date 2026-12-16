"""AI evaluation of mock interview answers, using the same chat model as the AI teacher.

Each answer is scored for relevance, accuracy (technical questions only), completeness and
clarity, with written strengths, missing points, suggestions and a stronger example answer.
The caller falls back to the mock scorer if this raises.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .ai import AIError, complete

SYSTEM = (
    "You are an experienced, fair interviewer who coaches candidates after a practice interview. "
    "You judge what the answer actually says, not its length. Respond with valid JSON only."
)
IRRELEVANT_TIP = "Answer the question that was asked: read it again and respond to its main point."
MAX_ITEMS = 4
MAX_ITEM_CHARS = 300
MAX_EXAMPLE_CHARS = 2000
ANSWER_TOKENS = 1200


def _language_rule(language: str) -> str:
    if not language or language == "English":
        return ""
    return (
        f"\nWrite every text value (strengths, missingConcepts, suggestions, strongerExample) in {language}, "
        "in its own script, keeping technical terms and code as they are. Keep the JSON keys in English."
    )


def _prompt(question: dict[str, Any], text: str, timed_out: bool) -> str:
    technical = question.get("category") == "technical"
    accuracy = '"accuracy": integer 0-10 (technical correctness), ' if technical else '"accuracy": null, '
    return f"""Evaluate this answer from a practice interview.

Question ({question.get("category", "general")}, {question.get("difficulty", "")}): {question.get("text", "")}
Reference answer from the question bank: {question.get("modelAnswer", "")}
Candidate's answer: {text}
{"The candidate ran out of time before finishing." if timed_out else ""}

First decide whether the answer is relevant. It is NOT relevant if it does not address this question at all:
it is about a different subject, is nonsense or random text, or only repeats the question. A weak, vague,
partly wrong or incomplete answer that is about this question IS relevant; score it low instead.
The answer may be written in any language (for example Tamil, Hindi or French); judge what it says, not the language.

Then score each item from 0 (missing or wrong) to 10 (excellent), as a real interviewer would. An answer that
is off-topic or wrong scores low however long it is; a short answer that is correct and complete can score high.

Respond with JSON only, in exactly this shape:
{{"relevant": true or false, "relevance": integer 0-10 (does it answer the question asked), {accuracy}"completeness": integer 0-10 (covers the key points), "clarity": integer 0-10 (clear and well organised), "strengths": [up to 3 short, specific strengths of this answer], "missingConcepts": [up to 3 key points the answer missed or got wrong], "suggestions": [up to 3 short, practical tips to improve this answer], "strongerExample": "a strong answer to this question in the candidate's voice, under 150 words"}}{_language_rule(str(question.get("language") or "English"))}"""


def _score(value: Any) -> int:
    try:
        return max(0, min(10, round(float(value))))
    except (TypeError, ValueError) as exc:
        raise AIError("The AI evaluation had a missing or invalid score.") from exc


def _texts(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    items = [str(item).strip()[:MAX_ITEM_CHARS] for item in value if str(item).strip()]
    return items[:MAX_ITEMS]


def _json(raw: str) -> dict[str, Any]:
    # Models sometimes wrap the JSON in a code fence or add a sentence around it.
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise AIError("The AI evaluation was not JSON.")
    try:
        data = json.loads(match.group(0))
    except ValueError as exc:
        raise AIError("The AI evaluation was not valid JSON.") from exc
    if not isinstance(data, dict):
        raise AIError("The AI evaluation was not a JSON object.")
    return data


def ai_evaluate_answer(question: dict[str, Any], text: str, timed_out: bool) -> dict[str, Any]:
    """Returns the evaluation as a camelCase dict, in the same shape as the mock scorer."""
    data = _json(complete(SYSTEM, [{"role": "user", "content": _prompt(question, text, timed_out)}], ANSWER_TOKENS))
    technical = question.get("category") == "technical"
    example = str(data.get("strongerExample") or "").strip()[:MAX_EXAMPLE_CHARS] or str(question.get("modelAnswer", ""))
    if data.get("relevant") is False:
        # An answer that is not about the question scores zero, whatever its length or style.
        return {
            "relevance": 0,
            "accuracy": 0 if technical else None,
            "completeness": 0,
            "clarity": 0,
            "overall": 0,
            "strengths": [],
            "missingConcepts": _texts(data.get("missingConcepts")),
            "suggestions": [IRRELEVANT_TIP, *_texts(data.get("suggestions"))][:MAX_ITEMS],
            "strongerExample": example,
            "irrelevant": True,
        }
    relevance = _score(data.get("relevance"))
    completeness = _score(data.get("completeness"))
    clarity = _score(data.get("clarity"))
    accuracy = _score(data.get("accuracy")) if technical else None
    scores = [relevance, completeness, clarity] + ([accuracy] if accuracy is not None else [])
    return {
        "relevance": relevance,
        "accuracy": accuracy,
        "completeness": completeness,
        "clarity": clarity,
        "overall": round(sum(scores) / len(scores)),
        "strengths": _texts(data.get("strengths")),
        "missingConcepts": _texts(data.get("missingConcepts")),
        "suggestions": _texts(data.get("suggestions")),
        "strongerExample": example,
        "irrelevant": False,
    }
