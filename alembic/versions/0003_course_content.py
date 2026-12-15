"""Course content table (AI course steps, topic outlines, diagrams, practice problems, text templates).

The rows come from app/data/content.json and app/data/templates.json. The load runs only when
the table is empty, so running this migration again changes nothing.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-15

"""
import json
from pathlib import Path
from typing import Any, Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

DATA_DIR = Path(__file__).resolve().parents[2] / "app" / "data"

content_items = sa.table(
    "content_items",
    sa.column("kind", sa.String),
    sa.column("key", sa.String),
    sa.column("position", sa.Integer),
    sa.column("body", sa.JSON),
)


def _rows() -> list[dict[str, Any]]:
    content = json.loads((DATA_DIR / "content.json").read_text(encoding="utf-8"))
    templates = json.loads((DATA_DIR / "templates.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    def add(kind: str, key: str, position: int, body: Any) -> None:
        rows.append({"kind": kind, "key": key, "position": position, "body": body})

    for i, step in enumerate(content["aiSteps"]):
        add("ai_step", f"ai-{i + 1}", i, step)
    for i, outline in enumerate(content["outlines"]):
        add("outline", f"outline-{i + 1}", i, outline)
    for i, step in enumerate(content["genericOutline"]):
        add("generic_outline", f"generic-{i + 1}", i, step)
    for i, (diagram_id, definition) in enumerate(content["diagrams"].items()):
        add("diagram", diagram_id, i, definition)
    for i, problem in enumerate(content["pyProblems"]):
        add("py_problem", f"py-{i + 1}", i, {"text": problem})
    for i, (key, value) in enumerate(templates.items()):
        add("template", key, i, {"value": value})
    return rows


def upgrade() -> None:
    op.create_table(
        "content_items",
        sa.Column("kind", sa.String(length=30), nullable=False),
        sa.Column("key", sa.String(length=120), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("body", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("kind", "key"),
    )

    connection = op.get_bind()
    existing = connection.execute(sa.text("SELECT COUNT(*) FROM content_items")).scalar()
    if existing == 0:
        op.bulk_insert(content_items, _rows())


def downgrade() -> None:
    op.drop_table("content_items")
