"""Accounts, profile and preferences."""
from __future__ import annotations

import re
import secrets

from fastapi import APIRouter, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ..deps import CurrentUser, DbSession
from ..models import User
from ..schemas import ActivityIn, ActivityOut, LoginIn, PasswordChangeIn, PreferencesModel, ProfileIn, RegisterIn, TokenOut, UserOut
from ..security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# Checked when the email is unknown, so a failed login takes about the same time either way.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))
_DUPLICATE_EMAIL = "An account with this email already exists. Please log in instead."


def _normalise_email(value: str) -> str:
    email = value.strip().lower()
    if not _EMAIL_PATTERN.match(email):
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")
    return email


def _token_response(user: User) -> TokenOut:
    return TokenOut(
        access_token=create_access_token(user.id),
        user=UserOut.model_validate(user),
    )


@router.post("/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterIn, db: DbSession) -> TokenOut:
    email = _normalise_email(payload.email)
    if db.scalar(select(User).where(User.email == email)) is not None:
        raise HTTPException(status_code=409, detail=_DUPLICATE_EMAIL)
    user = User(email=email, password_hash=hash_password(payload.password), name=payload.name.strip())
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        # Another request registered the same email between the check and the insert.
        db.rollback()
        raise HTTPException(status_code=409, detail=_DUPLICATE_EMAIL)
    db.refresh(user)
    return _token_response(user)


@router.post("/login", response_model=TokenOut)
def login(payload: LoginIn, db: DbSession) -> TokenOut:
    email = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    stored_hash = user.password_hash if user is not None else _DUMMY_HASH
    password_ok = verify_password(payload.password, stored_hash)
    if user is None or not password_ok:
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    return _token_response(user)


@router.get("/me", response_model=UserOut)
def read_me(user: CurrentUser) -> UserOut:
    return UserOut.model_validate(user)


@router.patch("/me", response_model=UserOut)
def update_me(payload: ProfileIn, user: CurrentUser, db: DbSession) -> UserOut:
    changes = payload.model_dump(exclude_unset=True)
    for field, value in changes.items():
        if value is not None:
            setattr(user, field, value.strip() if isinstance(value, str) else value)
    db.commit()
    db.refresh(user)
    return UserOut.model_validate(user)


@router.get("/preferences", response_model=PreferencesModel)
def read_preferences(user: CurrentUser) -> PreferencesModel:
    return PreferencesModel.model_validate(user.preferences or {})


@router.put("/preferences", response_model=PreferencesModel)
def replace_preferences(payload: PreferencesModel, user: CurrentUser, db: DbSession) -> PreferencesModel:
    user.preferences = payload.model_dump(by_alias=True)
    db.commit()
    return payload


@router.post("/activity", response_model=ActivityOut)
def add_activity(payload: ActivityIn, user: CurrentUser, db: DbSession) -> ActivityOut:
    # The client sends the seconds since its last save; the server keeps the running total.
    user.active_seconds = (user.active_seconds or 0) + payload.seconds
    db.commit()
    return ActivityOut(active_seconds=user.active_seconds)


@router.put("/password", status_code=status.HTTP_204_NO_CONTENT)
def change_password(payload: PasswordChangeIn, user: CurrentUser, db: DbSession) -> Response:
    if not verify_password(payload.current_password, user.password_hash):
        raise HTTPException(status_code=400, detail="Your current password is incorrect.")
    user.password_hash = hash_password(payload.new_password)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
def delete_me(user: CurrentUser, db: DbSession) -> Response:
    # Journeys, reminders and interviews are removed by the ORM cascade.
    db.delete(user)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
