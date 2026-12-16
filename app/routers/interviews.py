"""AI Mock Interview records: create, save progress, submit for AI (or mock) evaluation, abandon."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Response, status
from sqlalchemy import select

from ..deps import CurrentUser, DbSession
from ..models import Interview, utcnow
from ..schemas import AnswerOut, InterviewCreate, InterviewOut, InterviewPatch
from ..services.ai import AIError, AIUnavailable, ai_enabled
from ..services.decisions import decision_enabled, score_answer
from ..services.evaluation import evaluate_answer
from ..services.interview_ai import ai_evaluate_answer

# Answers are marked at the same time, so a long interview does not take minutes.
PARALLEL_SCORING = 5

router = APIRouter(prefix="/interviews", tags=["interviews"])


def _owned(db: DbSession, user: CurrentUser, interview_id: str) -> Interview:
    interview = db.get(Interview, interview_id)
    if interview is None or interview.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Interview not found.")
    return interview


def _out(interview: Interview) -> InterviewOut:
    return InterviewOut.model_validate(
        {
            "id": interview.id,
            "config": interview.config,
            "questions": interview.questions,
            "answers": interview.answers,
            "progress": interview.progress,
            "started_at": interview.started_at,
            "completed_at": interview.completed_at,
            "abandoned_at": interview.abandoned_at,
            "overall": interview.overall,
            "evaluator": interview.evaluator,
        }
    )


@router.get("", response_model=list[InterviewOut])
def list_interviews(user: CurrentUser, db: DbSession) -> list[InterviewOut]:
    rows = db.scalars(
        select(Interview)
        .where(Interview.owner_id == user.id, Interview.abandoned_at.is_(None))
        .order_by(Interview.started_at.desc())
    ).all()
    return [_out(row) for row in rows]


@router.post("", response_model=InterviewOut, status_code=status.HTTP_201_CREATED)
def create_interview(payload: InterviewCreate, user: CurrentUser, db: DbSession) -> InterviewOut:
    now = utcnow()
    # As in the app, starting a new interview ends any unfinished one.
    unfinished = db.scalars(
        select(Interview).where(
            Interview.owner_id == user.id,
            Interview.completed_at.is_(None),
            Interview.abandoned_at.is_(None),
        )
    ).all()
    for old in unfinished:
        old.abandoned_at = now

    interview = Interview(
        owner_id=user.id,
        config=payload.config.model_dump(by_alias=True),
        questions=[question.model_dump(by_alias=True) for question in payload.questions],
        answers=[],
        progress={"index": 0, "reviewing": False},
        started_at=now,
        evaluator="mock",
    )
    db.add(interview)
    db.commit()
    db.refresh(interview)
    return _out(interview)


@router.get("/{interview_id}", response_model=InterviewOut)
def get_interview(interview_id: str, user: CurrentUser, db: DbSession) -> InterviewOut:
    return _out(_owned(db, user, interview_id))


@router.patch("/{interview_id}", response_model=InterviewOut)
def save_progress(interview_id: str, payload: InterviewPatch, user: CurrentUser, db: DbSession) -> InterviewOut:
    interview = _owned(db, user, interview_id)
    if interview.completed_at is not None:
        raise HTTPException(status_code=409, detail="This interview has already been submitted.")
    if interview.abandoned_at is not None:
        raise HTTPException(status_code=409, detail="This interview was replaced by a newer one.")

    question_ids = {question["id"] for question in interview.questions}
    if payload.answers is not None:
        for answer in payload.answers:
            if answer.question_id not in question_ids:
                raise HTTPException(status_code=422, detail=f"Unknown question: {answer.question_id}")
        interview.answers = [
            {"questionId": a.question_id, "text": a.text, "timedOut": a.timed_out, "evaluation": None}
            for a in payload.answers
        ]
    if payload.progress is not None:
        interview.progress = payload.progress.model_dump(by_alias=True)

    db.commit()
    db.refresh(interview)
    return _out(interview)


@router.post("/{interview_id}/submit", response_model=InterviewOut)
def submit_interview(interview_id: str, user: CurrentUser, db: DbSession) -> InterviewOut:
    # Lock the row so two submits cannot both evaluate and store results (SQLite ignores the lock).
    interview = db.get(Interview, interview_id, with_for_update=True)
    if interview is None or interview.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Interview not found.")
    if interview.completed_at is not None:
        raise HTTPException(status_code=409, detail="This interview has already been submitted.")
    if interview.abandoned_at is not None:
        raise HTTPException(status_code=409, detail="This interview was replaced by a newer one.")

    given = {answer["questionId"]: answer for answer in interview.answers}
    entries: list[tuple[dict[str, Any], str, bool]] = []
    for question in interview.questions:
        answer = given.get(question["id"], {"text": "", "timedOut": False})
        entries.append((question, str(answer.get("text", "")), bool(answer.get("timedOut", False))))

    # The AI writes its feedback in the language the learner chose in Settings.
    language = str((user.preferences or {}).get("language") or "English")
    ai_results = _ai_evaluations([({**question, "language": language}, text, timed_out) for question, text, timed_out in entries])
    results: list[dict[str, Any]] = []
    for index, (question, text, timed_out) in enumerate(entries):
        evaluation = ai_results.get(index) if ai_results is not None else None
        if evaluation is None:
            evaluation = evaluate_answer(question, text, timed_out)
        results.append(
            AnswerOut.model_validate(
                {
                    "questionId": question["id"],
                    "text": text,
                    "timedOut": timed_out,
                    "evaluation": evaluation,
                }
            ).model_dump(by_alias=True)
        )

    scores = [r["evaluation"]["overall"] for r in results]
    interview.answers = results
    interview.overall = round(sum(scores) / len(scores), 1) if scores else 0.0
    interview.completed_at = utcnow()
    # "ai" only when every answer that had text was scored by the AI.
    interview.evaluator = "ai" if ai_results else "mock"
    db.commit()
    db.refresh(interview)
    return _out(interview)


def _scorer() -> Callable[[dict[str, Any], str, bool], dict[str, Any] | None] | None:
    """The best available AI scorer: the chat model (written feedback), else the decision model (scores only)."""
    if ai_enabled():
        return ai_evaluate_answer
    if decision_enabled():
        return lambda question, text, _timed_out: score_answer(question, text)
    return None


def _ai_evaluations(entries: list[tuple[dict[str, Any], str, bool]]) -> dict[int, dict[str, Any]] | None:
    """AI evaluations of every answer that has text, by position. None if the AI is off or could not
    mark every answer: then the whole interview uses the mock scorer, so one record is never a mix."""
    scorer = _scorer()
    answered = [i for i, (_, text, _) in enumerate(entries) if text.strip()]
    if scorer is None or not answered:
        return None

    def attempt(index: int) -> dict[str, Any] | None:
        question, text, timed_out = entries[index]
        try:
            return scorer(question, text, timed_out)
        except (AIError, AIUnavailable):
            return None

    with ThreadPoolExecutor(max_workers=min(PARALLEL_SCORING, len(answered))) as pool:
        found = dict(zip(answered, pool.map(attempt, answered)))
    # One more try for any answer the model failed on (for example a reply that was not valid JSON).
    for index in [i for i, evaluation in found.items() if evaluation is None]:
        found[index] = attempt(index)
    if any(evaluation is None for evaluation in found.values()):
        return None
    return {i: evaluation for i, evaluation in found.items() if evaluation is not None}


@router.post("/{interview_id}/abandon", status_code=status.HTTP_204_NO_CONTENT)
def abandon_interview(interview_id: str, user: CurrentUser, db: DbSession) -> Response:
    interview = _owned(db, user, interview_id)
    if interview.completed_at is not None:
        raise HTTPException(status_code=409, detail="A submitted interview cannot be abandoned.")
    if interview.abandoned_at is None:
        interview.abandoned_at = utcnow()
        db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
