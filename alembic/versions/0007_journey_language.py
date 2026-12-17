"""The language a journey's lessons were taught in, shown on its certificate.

A nullable column: journeys created before this have no recorded language, and their certificates
show the course name alone rather than a guessed language.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-17

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0007"
down_revision: Union[str, None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Databases that ran this change earlier, under an older revision number, already have the column.
    columns = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("journeys")}
    if "language" in columns:
        return
    op.add_column("journeys", sa.Column("language", sa.String(length=40), nullable=True))


def downgrade() -> None:
    op.drop_column("journeys", "language")
