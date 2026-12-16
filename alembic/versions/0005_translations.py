"""Shared cache of AI translations of interface and lesson text.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-16

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: Union[str, None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # The app also creates missing tables at startup, so the table may already exist.
    if sa.inspect(op.get_bind()).has_table("translations"):
        return
    op.create_table(
        "translations",
        sa.Column("language", sa.String(40), primary_key=True),
        sa.Column("source_hash", sa.String(64), primary_key=True),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("translated", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("translations")
