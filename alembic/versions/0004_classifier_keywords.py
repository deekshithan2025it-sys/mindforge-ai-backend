"""Topic classifier keywords (skills, object words and subject tracks), stored as course content.

The rows come from app/data/classifier.json. They are added only when no classifier rows exist,
so running this migration again changes nothing.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-15

"""
import json
from pathlib import Path
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: Union[str, None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

DATA_FILE = Path(__file__).resolve().parents[2] / "app" / "data" / "classifier.json"

content_items = sa.table(
    "content_items",
    sa.column("kind", sa.String),
    sa.column("key", sa.String),
    sa.column("position", sa.Integer),
    sa.column("body", sa.JSON),
)


def upgrade() -> None:
    connection = op.get_bind()
    existing = connection.execute(sa.text("SELECT COUNT(*) FROM content_items WHERE kind = 'classifier'")).scalar()
    if existing == 0:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        rows = [
            {"kind": "classifier", "key": key, "position": position, "body": {"value": value}}
            for position, (key, value) in enumerate(data.items())
            if key != "messages"
        ]
        # The classifier's user-facing notes are text templates, stored with the other templates.
        rows += [
            {"kind": "template", "key": key, "position": position, "body": {"value": value}}
            for position, (key, value) in enumerate(data["messages"].items())
        ]
        op.bulk_insert(content_items, rows)


def downgrade() -> None:
    op.execute("DELETE FROM content_items WHERE kind = 'classifier'")
    op.execute("DELETE FROM content_items WHERE kind = 'template' AND key LIKE 'classify.%'")
