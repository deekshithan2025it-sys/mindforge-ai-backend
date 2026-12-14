"""Journey attempts (attempt, previous_attempt_id, closed, closed_at).

Existing databases already have the base tables (created earlier with create_all), so
create_all here only fills in tables that are missing. The ALTER statements use
IF NOT EXISTS, so the migration is safe on both an existing database and a fresh one.
User.active_seconds and User.preferences already exist and need no change.

Revision ID: 0001
Revises:
Create Date: 2026-12-14

"""
from typing import Sequence, Union

from alembic import op

from app.database import Base
from app import models  # noqa: F401  (registers tables on Base.metadata)

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind)
    op.execute("ALTER TABLE journeys ADD COLUMN IF NOT EXISTS attempt INTEGER NOT NULL DEFAULT 1")
    op.execute("ALTER TABLE journeys ADD COLUMN IF NOT EXISTS previous_attempt_id VARCHAR(36)")
    op.execute("ALTER TABLE journeys ADD COLUMN IF NOT EXISTS closed BOOLEAN NOT NULL DEFAULT FALSE")
    op.execute("ALTER TABLE journeys ADD COLUMN IF NOT EXISTS closed_at TIMESTAMP WITH TIME ZONE")


def downgrade() -> None:
    op.execute("ALTER TABLE journeys DROP COLUMN IF EXISTS closed_at")
    op.execute("ALTER TABLE journeys DROP COLUMN IF EXISTS closed")
    op.execute("ALTER TABLE journeys DROP COLUMN IF EXISTS previous_attempt_id")
    op.execute("ALTER TABLE journeys DROP COLUMN IF EXISTS attempt")
