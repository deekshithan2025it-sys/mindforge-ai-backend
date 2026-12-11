"""Reminders for the signed-in user."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response, status
from sqlalchemy import select

from ..deps import CurrentUser, DbSession
from ..models import Reminder
from ..schemas import ReminderIn, ReminderOut

router = APIRouter(prefix="/reminders", tags=["reminders"])


@router.get("", response_model=list[ReminderOut])
def list_reminders(user: CurrentUser, db: DbSession) -> list[ReminderOut]:
    rows = db.scalars(select(Reminder).where(Reminder.owner_id == user.id).order_by(Reminder.at)).all()
    return [ReminderOut.model_validate(row) for row in rows]


@router.post("", response_model=ReminderOut, status_code=status.HTTP_201_CREATED)
def create_reminder(payload: ReminderIn, user: CurrentUser, db: DbSession) -> ReminderOut:
    reminder = Reminder(owner_id=user.id, title=payload.title.strip(), at=payload.at)
    db.add(reminder)
    db.commit()
    db.refresh(reminder)
    return ReminderOut.model_validate(reminder)


@router.delete("/{reminder_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_reminder(reminder_id: str, user: CurrentUser, db: DbSession) -> Response:
    reminder = db.get(Reminder, reminder_id)
    if reminder is None or reminder.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Reminder not found.")
    db.delete(reminder)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
