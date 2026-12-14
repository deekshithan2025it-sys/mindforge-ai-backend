"""AI teacher and marking. The server holds the API key; the browser only sends prompts."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from ..deps import CurrentUser
from ..schemas import AiMessagesIn, AiMessagesOut, AiStatusOut
from ..services.ai import AIError, AIUnavailable, ai_enabled, complete

router = APIRouter(prefix="/ai", tags=["ai"])


@router.get("/status", response_model=AiStatusOut)
def ai_status(_: CurrentUser) -> AiStatusOut:
    return AiStatusOut(enabled=ai_enabled())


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
