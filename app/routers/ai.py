"""AI teacher and marking. The server holds the API key; the browser only sends prompts."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from ..deps import CurrentUser, DbSession
from typing import Any

from ..schemas import AiMessagesIn, AiMessagesOut, AiStatusOut, DecisionIn, GradeIn, GradeOut, MentorIn, MentorOut, RetrieveIn, RetrieveOut, SourceOut, TranslateIn, TranslateOut
from ..services.ai import AIError, AIUnavailable, ai_enabled, complete, stream, vision_enabled
from ..services.decisions import decide, decision_enabled, grade_submission, pick_passage
from ..services.knowledge import retrieve
from ..services.translation import LANGUAGES, translate_reporting

router = APIRouter(prefix="/ai", tags=["ai"])


@router.get("/status", response_model=AiStatusOut)
def ai_status(_: CurrentUser) -> AiStatusOut:
    return AiStatusOut(enabled=ai_enabled(), decision_enabled=decision_enabled(), vision_enabled=vision_enabled())


@router.post("/messages", response_model=AiMessagesOut)
def ai_messages(payload: AiMessagesIn, _: CurrentUser) -> AiMessagesOut:
    messages = [{"role": m.role, "content": m.content} for m in payload.messages]
    try:
        text = complete(payload.system, messages, payload.max_tokens)
    except AIUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except AIError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    return AiMessagesOut(text=text)


@router.post("/messages/stream")
def ai_messages_stream(payload: AiMessagesIn, _: CurrentUser) -> StreamingResponse:
    """Same as /messages, but the answer is sent as plain text pieces while the model writes it."""
    messages = [{"role": m.role, "content": m.content} for m in payload.messages]
    try:
        pieces = stream(payload.system, messages, payload.max_tokens)
    except AIUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    except AIError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    # No caching or proxy buffering, so each piece reaches the browser straight away.
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return StreamingResponse(pieces, media_type="text/plain; charset=utf-8", headers=headers)


@router.post("/decisions")
def ai_decision(payload: DecisionIn, _: CurrentUser) -> dict[str, Any]:
    # Returns the decision service's answer as it was sent.
    try:
        return decide(payload.state, payload.questions)
    except AIUnavailable:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="The decision model is not set up on the server yet.")
    except AIError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))


@router.post("/grade", response_model=GradeOut)
def ai_grade(payload: GradeIn, _: CurrentUser) -> GradeOut:
    try:
        result = grade_submission(payload.task_title, payload.criteria, payload.submission, payload.format, payload.run_output)
    except AIUnavailable:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="The decision model is not set up on the server yet.")
    except AIError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    return GradeOut(**result)


@router.post("/mentor", response_model=MentorOut)
def ai_mentor(payload: MentorIn, _: CurrentUser) -> MentorOut:
    # Picks the lesson passage that best answers the student's question.
    try:
        result = pick_passage(payload.question, payload.lesson_title, payload.passages)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except AIUnavailable:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="The decision model is not set up on the server yet.")
    except AIError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    return MentorOut(**result)


@router.post("/translate", response_model=TranslateOut)
def ai_translate(payload: TranslateIn, _: CurrentUser, db: DbSession) -> TranslateOut:
    """Translates interface and lesson text into one of the languages offered in Settings."""
    if payload.language not in LANGUAGES:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"Translation into {payload.language} is not offered.")
    try:
        translations, missing = translate_reporting(db, payload.language, payload.texts)
        return TranslateOut(translations=translations, missing=missing)
    except AIUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))


@router.post("/retrieve", response_model=RetrieveOut)
def ai_retrieve(payload: RetrieveIn, user: CurrentUser, db: DbSession) -> RetrieveOut:
    """Finds the passages that best answer a question (the retrieval step of RAG).

    Searches the learner's own journeys, the course library, the interview question bank and the
    MindForge AI guide, as asked. The caller passes the passages to the chat model with the question.
    """
    passages, method = retrieve(db, user.id, payload.query, payload.scopes, payload.journey_id, payload.step, payload.limit)
    return RetrieveOut(sources=[SourceOut.model_validate(p.out()) for p in passages], method=method)
