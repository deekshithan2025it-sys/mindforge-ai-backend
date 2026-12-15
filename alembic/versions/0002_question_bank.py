"""Interview question bank table, loaded with the starter questions.

The rows come from app/data/questions.json. The load runs only when the table is empty,
so running this migration again changes nothing.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-15

"""
import json
from pathlib import Path
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

DATA_FILE = Path(__file__).resolve().parents[2] / "app" / "data" / "questions.json"

question_bank = sa.table(
    "question_bank",
    sa.column("id", sa.String),
    sa.column("category", sa.String),
    sa.column("difficulty", sa.String),
    sa.column("role", sa.String),
    sa.column("text", sa.Text),
    sa.column("model_answer", sa.Text),
)


def upgrade() -> None:
    op.create_table(
        "question_bank",
        sa.Column("id", sa.String(length=80), primary_key=True),
        sa.Column("category", sa.String(length=20), nullable=False),
        sa.Column("difficulty", sa.String(length=20), nullable=False),
        sa.Column("role", sa.String(length=20), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("model_answer", sa.Text(), nullable=False),
    )
    op.create_index("ix_question_bank_category", "question_bank", ["category"])
    op.create_index("ix_question_bank_role", "question_bank", ["role"])

    connection = op.get_bind()
    existing = connection.execute(sa.text("SELECT COUNT(*) FROM question_bank")).scalar()
    if existing == 0:
        rows = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        op.bulk_insert(
            question_bank,
            [
                {
                    "id": row["id"],
                    "category": row["category"],
                    "difficulty": row["difficulty"],
                    "role": row["role"],
                    "text": row["text"],
                    "model_answer": row["modelAnswer"],
                }
                for row in rows
            ],
        )


def downgrade() -> None:
    op.drop_index("ix_question_bank_role", table_name="question_bank")
    op.drop_index("ix_question_bank_category", table_name="question_bank")
    op.drop_table("question_bank")
