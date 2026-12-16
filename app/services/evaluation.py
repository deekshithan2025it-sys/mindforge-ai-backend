"""Interview answer evaluation.

This is a MOCK evaluator. It scores answers from their length and never judges meaning.
Results are labelled as mock everywhere they are shown. To use a real AI evaluator, replace
`evaluate_answer` with a call to that service and set the record's `evaluator` to "ai".
"""
from __future__ import annotations

import re
from typing import Any

from ..schemas import QuestionEvaluationOut

EVALUATION_LABEL = "Mock Evaluation – Not AI Generated"


IRRELEVANT_TIP = "Answer the question that was asked: read it again and respond to its main point."
# Answers this long that share no meaningful word with the question or reference answer are off-topic.
MIN_WORDS_TO_JUDGE = 6
_COMMON = set(
    "about after also because been being could does doing done from have having here into just like make made many more most much must need only other over some such than that their them then there these they this those through very want were what when where which while will with would your yours really thing things think know good well time".split()
)


def _key_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {re.sub(r"(ing|ed|es|s)$", "", w) for w in words if len(w) >= 4 and w not in _COMMON}


def looks_irrelevant(question: dict[str, Any], text: str) -> bool:
    """A cautious check used without the AI: true only for a substantial answer with no word in
    common with the question or its reference answer. Technical questions only: a good personal
    story for a behavioural or HR question can share no words with the question."""
    if question.get("category") != "technical":
        return False
    # Answers may be written in the learner's language (Tamil, Hindi...). Words in another script cannot
    # be compared with the English question, so such an answer is never judged irrelevant here.
    letters = re.findall(r"[^\W\d_]", text)
    if letters and sum(1 for ch in letters if ch.isascii()) < len(letters) * 0.6:
        return False
    answer = _key_words(text)
    if len(answer) < MIN_WORDS_TO_JUDGE:
        return False
    topic = _key_words(f"{question.get('text', '')} {question.get('modelAnswer', '')}")
    return not (answer & topic)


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

    if looks_irrelevant(question, text):
        evaluation = QuestionEvaluationOut(
            relevance=0,
            accuracy=0 if is_technical else None,
            completeness=0,
            clarity=0,
            overall=0,
            strengths=[],
            missing_concepts=[],
            suggestions=[IRRELEVANT_TIP],
            stronger_example=model_answer,
            irrelevant=True,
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
