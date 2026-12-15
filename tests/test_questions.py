"""Interview question bank: served from the database, and the seed file is well formed."""
import json
from pathlib import Path

from app.database import SessionLocal
from app.models import BankQuestion

SEED_FILE = Path(__file__).resolve().parents[1] / "app" / "data" / "questions.json"


def _add_question(**fields):
    with SessionLocal() as db:
        db.add(BankQuestion(**fields))
        db.commit()


def test_questions_need_sign_in(client):
    assert client.get("/api/v1/questions").status_code == 401


def test_questions_come_from_the_database(client, headers):
    _add_question(
        id="technical-beginner-1",
        category="technical",
        difficulty="beginner",
        role=None,
        text="What is a variable?",
        model_answer="A named place that holds a value.",
    )
    _add_question(
        id="python-advanced-1",
        category="technical",
        difficulty="advanced",
        role="python",
        text="How does the GIL affect threads?",
        model_answer="It lets only one thread run Python bytecode at a time.",
    )

    response = client.get("/api/v1/questions", headers=headers)
    assert response.status_code == 200, response.text
    rows = {row["id"]: row for row in response.json()}
    assert rows["technical-beginner-1"] == {
        "id": "technical-beginner-1",
        "category": "technical",
        "difficulty": "beginner",
        "role": None,
        "text": "What is a variable?",
        "modelAnswer": "A named place that holds a value.",
    }
    assert rows["python-advanced-1"]["role"] == "python"


def test_seed_file_is_complete_and_well_formed():
    rows = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    assert len(rows) == 102
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids)), "question ids must be unique"
    assert {row["category"] for row in rows} == {"technical", "hr", "behavioral", "general"}
    assert {row["difficulty"] for row in rows} == {"beginner", "intermediate", "advanced"}
    assert all(row["text"].strip() and row["modelAnswer"].strip() for row in rows)
    roles = {row["role"] for row in rows if row["role"]}
    assert roles == {"python", "java", "frontend", "backend", "fullstack", "aiml", "data"}
