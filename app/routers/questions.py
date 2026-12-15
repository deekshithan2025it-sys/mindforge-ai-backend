"""Interview question bank. The app reads questions and model answers from here."""
from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import select

from ..deps import CurrentUser, DbSession
from ..models import BankQuestion
from ..schemas import QuestionOut

router = APIRouter(prefix="/questions", tags=["questions"])


@router.get("", response_model=list[QuestionOut])
def list_questions(_: CurrentUser, db: DbSession) -> list[QuestionOut]:
    rows = db.scalars(select(BankQuestion).order_by(BankQuestion.category, BankQuestion.difficulty, BankQuestion.id)).all()
    return [QuestionOut.model_validate(row) for row in rows]
