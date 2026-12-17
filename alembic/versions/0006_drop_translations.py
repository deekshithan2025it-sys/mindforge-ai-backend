"""Remove the AI translation cache: the interface is translated by files in the frontend, without AI.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-17

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: Union[str, None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if sa.inspect(op.get_bind()).has_table("translations"):
        op.drop_table("translations")


def downgrade() -> None:
    op.create_table(
        "translations",
        sa.Column("language", sa.String(40), primary_key=True),
        sa.Column("source_hash", sa.String(64), primary_key=True),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("translated", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
