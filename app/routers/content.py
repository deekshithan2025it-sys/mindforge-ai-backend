"""Course content: AI course steps, topic outlines, diagrams, practice problems and text templates."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from sqlalchemy import select

from ..deps import CurrentUser, DbSession
from ..models import ContentItem
from ..schemas import ContentOut

router = APIRouter(prefix="/content", tags=["content"])


@router.get("", response_model=ContentOut)
def get_content(_: CurrentUser, db: DbSession) -> ContentOut:
    rows = db.scalars(select(ContentItem).order_by(ContentItem.kind, ContentItem.position, ContentItem.key)).all()
    grouped: dict[str, list[ContentItem]] = {}
    for row in rows:
        grouped.setdefault(row.kind, []).append(row)

    def bodies(kind: str) -> list[Any]:
        return [row.body for row in grouped.get(kind, [])]

    return ContentOut(
        ai_steps=bodies("ai_step"),
        outlines=bodies("outline"),
        generic_outline=bodies("generic_outline"),
        diagrams={row.key: row.body for row in grouped.get("diagram", [])},
        py_problems=[row.body["text"] for row in grouped.get("py_problem", [])],
        templates={row.key: row.body["value"] for row in grouped.get("template", [])},
        classifier={row.key: row.body["value"] for row in grouped.get("classifier", [])},
    )
