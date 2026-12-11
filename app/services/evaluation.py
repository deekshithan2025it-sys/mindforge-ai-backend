"""Interview answer evaluation.

This is a MOCK evaluator. It scores answers from their length and never judges meaning.
Results are labelled as mock everywhere they are shown. To use a real AI evaluator, replace
`evaluate_answer` with a call to that service and set the record's `evaluator` to "ai".
"""
from __future__ import annotations

from typing import Any

from ..schemas import QuestionEvaluationOut

EVALUATION_LABEL = "Mock Evaluation – Not AI Generated"


def _clamp(value: int) -> int:
    return max(0, min(10, value))


def evaluate_answer(question: dict[str, Any], text: str, timed_out: bool) -> dict[str, Any]:
    """Returns the evaluation as a camelCase dict, ready to store with the answer."""
    is_technical = question.get("category") == "technical"
    model_answer = str(question.get("modelAnswer", ""))
    words = len(text.split())

    if words == 0:
        evaluation = QuestionEvaluationOut(
            relevance=0,
            accuracy=0 if is_technical else None,
            completeness=0,
            clarity=0,
            overall=0,
            strengths=[],
            missing_concepts=["No answer was given."],
            suggestions=["Give a partial answer if you are unsure. Some answer is better than none."],
            stronger_example=model_answer,
        )
        return evaluation.model_dump(by_alias=True)

    length_score = _clamp(words // 10 + 1)
    relevance = length_score
    completeness = _clamp(words // 15 + 1)
    clarity = 6 if 20 <= words <= 150 else 5
    accuracy = length_score if is_technical else None
    scores = [relevance, completeness, clarity] + ([accuracy] if accuracy is not None else [])
    overall = round(sum(scores) / len(scores))

    suggestions: list[str] = []
    if words < 25:
        suggestions.append("Add a specific example from your own experience.")
    if timed_out:
        suggestions.append("Practise giving a complete answer within the time limit.")

    evaluation = QuestionEvaluationOut(
        relevance=relevance,
        accuracy=accuracy,
        completeness=completeness,
        clarity=clarity,
        overall=_clamp(overall),
        strengths=["You made a clear attempt at the question."],
        missing_concepts=[],
        suggestions=suggestions,
        stronger_example=model_answer,
    )
    return evaluation.model_dump(by_alias=True)
