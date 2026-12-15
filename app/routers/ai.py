"""AI teacher and marking. The server holds the API key; the browser only sends prompts."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from ..deps import CurrentUser
from typing import Any

from ..schemas import AiMessagesIn, AiMessagesOut, AiStatusOut, DecisionIn, GradeIn, GradeOut
from ..services.ai import AIError, AIUnavailable, ai_enabled, complete
from ..services.decisions import decide, decision_enabled, grade_submission

router = APIRouter(prefix="/ai", tags=["ai"])


@router.get("/status", response_model=AiStatusOut)
def ai_status(_: CurrentUser) -> AiStatusOut:
    return AiStatusOut(enabled=ai_enabled(), decision_enabled=decision_enabled())


@router.post("/messages", response_model=AiMessagesOut)
def ai_messages(payload: AiMessagesIn, _: CurrentUser) -> AiMessagesOut:
    messages = [{"role": m.role, "content": m.content} for m in payload.messages]
    try:
        text = complete(payload.system, messages, payload.max_tokens)
    except AIUnavailable:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="AI is not set up on the server yet.")
    except AIError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc))
    return AiMessagesOut(text=text)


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
