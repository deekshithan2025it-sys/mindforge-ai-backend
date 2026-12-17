"""Database tables. Nested lesson, question and answer content is stored as JSON documents."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, LargeBinary, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    name: Mapped[str] = mapped_column(String(120))
    country: Mapped[str] = mapped_column(String(80), default="")
    mobile: Mapped[str] = mapped_column(String(32), default="")
    dob: Mapped[str] = mapped_column(String(20), default="")
    gender: Mapped[str] = mapped_column(String(32), default="")
    active_seconds: Mapped[int] = mapped_column(Integer, default=0)
    preferences: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    journeys: Mapped[list[Journey]] = relationship(back_populates="owner", cascade="all, delete-orphan")
    reminders: Mapped[list[Reminder]] = relationship(back_populates="owner", cascade="all, delete-orphan")
    interviews: Mapped[list[Interview]] = relationship(back_populates="owner", cascade="all, delete-orphan")


class Journey(Base):
    __tablename__ = "journeys"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    topic: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    difficulty: Mapped[str] = mapped_column(String(40))
    bucket: Mapped[str | None] = mapped_column(String(20), nullable=True)
    track: Mapped[str | None] = mapped_column(String(80), nullable=True)
    task_format: Mapped[str | None] = mapped_column(String(20), nullable=True)
    certified: Mapped[bool] = mapped_column(Boolean, default=False)
    # The language the lessons were written in, recorded when the journey is created. It belongs to
    # the journey, not to the user's interface setting. NULL for journeys created before it existed.
    language: Mapped[str | None] = mapped_column(String(40), nullable=True)
    final_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    final_task_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    final_task_notes: Mapped[list[str]] = mapped_column(JSON, default=list)
    final_task_feedback: Mapped[list[str]] = mapped_column(JSON, default=list)
    final_mcq_attempts: Mapped[int] = mapped_column(Integer, default=0)
    final_task_attempts: Mapped[int] = mapped_column(Integer, default=0)
    attempt: Mapped[int] = mapped_column(Integer, default=1)
    previous_attempt_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    closed: Mapped[bool] = mapped_column(Boolean, default=False)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    owner: Mapped[User] = relationship(back_populates="journeys")
    steps: Mapped[list[Step]] = relationship(
        back_populates="journey", cascade="all, delete-orphan", order_by="Step.number"
    )


class Step(Base):
    __tablename__ = "steps"
    __table_args__ = (UniqueConstraint("journey_id", "number", name="uq_step_number"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    journey_id: Mapped[str] = mapped_column(ForeignKey("journeys.id", ondelete="CASCADE"), index=True)
    number: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(300))
    objective: Mapped[str] = mapped_column(Text, default="")
    lesson: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    activity: Mapped[str] = mapped_column(Text, default="")
    instructions: Mapped[list[str]] = mapped_column(JSON, default=list)
    expected_output: Mapped[str] = mapped_column(Text, default="")
    skills: Mapped[list[str]] = mapped_column(JSON, default=list)
    mcq: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    tasks: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    bookmarked: Mapped[bool] = mapped_column(Boolean, default=False)
    notes: Mapped[str] = mapped_column(Text, default="")
    mcq_status: Mapped[str] = mapped_column(String(20), default="not_attempted")
    mcq_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mcq_attempts: Mapped[int] = mapped_column(Integer, default=0)
    task_notes: Mapped[list[str]] = mapped_column(JSON, default=list)
    task_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    task_feedback: Mapped[list[str]] = mapped_column(JSON, default=list)
    task_attempts: Mapped[int] = mapped_column(Integer, default=0)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    chat: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)

    journey: Mapped[Journey] = relationship(back_populates="steps")


class Reminder(Base):
    __tablename__ = "reminders"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(300))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    owner: Mapped[User] = relationship(back_populates="reminders")


class Interview(Base):
    __tablename__ = "interviews"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    config: Mapped[dict[str, Any]] = mapped_column(JSON)
    questions: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    answers: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    progress: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    abandoned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    overall: Mapped[float | None] = mapped_column(nullable=True)
    evaluator: Mapped[str] = mapped_column(String(10), default="mock")

    owner: Mapped[User] = relationship(back_populates="interviews")


class ContentItem(Base):
    """Course content: AI course steps, topic outlines, diagrams, practice problems and text templates.

    kind  -- which collection the row belongs to (ai_step, outline, generic_outline, diagram, py_problem, template)
    key   -- unique within its kind
    body  -- the content itself, as JSON
    """

    __tablename__ = "content_items"

    kind: Mapped[str] = mapped_column(String(30), primary_key=True)
    key: Mapped[str] = mapped_column(String(120), primary_key=True)
    position: Mapped[int] = mapped_column(Integer, default=0)
    body: Mapped[Any] = mapped_column(JSON)


class BankQuestion(Base):
    """Interview question bank. Rows are managed by migrations and the seed data, not by users."""

    __tablename__ = "question_bank"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    category: Mapped[str] = mapped_column(String(20), index=True)
    difficulty: Mapped[str] = mapped_column(String(20))
    role: Mapped[str | None] = mapped_column(String(20), nullable=True, index=True)
    text: Mapped[str] = mapped_column(Text)
    model_answer: Mapped[str] = mapped_column(Text)


class Translation(Base):
    """AI translations of interface and lesson text, shared by all users so each text is translated once.

    source_hash -- SHA-256 of the English text, so long texts can be looked up by a short key
    """

    __tablename__ = "translations"

    language: Mapped[str] = mapped_column(String(40), primary_key=True)
    source_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    source: Mapped[str] = mapped_column(Text)
    translated: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Embedding(Base):
    """The vector index for retrieval (RAG): one embedding per distinct passage text.

    Passages are found by the SHA-256 of their text, so a lesson that changes simply gets new
    vectors, and the same passage is never embedded twice.
    vector -- float32 values, packed
    """

    __tablename__ = "embeddings"

    model: Mapped[str] = mapped_column(String(80), primary_key=True)
    text_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    vector: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
