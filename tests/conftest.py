"""Test setup: a dedicated PostgreSQL test database and a fixed JWT secret. Set before the app is imported.

Every test starts from empty tables. Use a database name that holds no data you need.
"""
import os

# Override with TEST_DATABASE_URL. The default needs a PostgreSQL database named mindforge_test.
os.environ["DATABASE_URL"] = os.getenv(
    "TEST_DATABASE_URL", "postgresql+psycopg://mindforge:mindforge@localhost:5432/mindforge_test"
)
os.environ["JWT_SECRET"] = "test-secret-that-is-long-enough-for-hs256-0123456789"
os.environ["APP_ENV"] = "test"
# Tests never call the real AI services, even when backend/.env has keys. Empty values win over the file.
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["NVIDIA_API_KEY"] = ""

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import Base, engine  # noqa: E402
from app.main import app  # noqa: E402

PASSWORD = "secret12"


@pytest.fixture()
def client():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client


def register(client, email="ada@example.com", name="Ada Lovelace"):
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": PASSWORD, "name": name},
    )
    assert response.status_code == 201, response.text
    return {"Authorization": f"Bearer {response.json()['accessToken']}"}


@pytest.fixture()
def headers(client):
    return register(client)


def journey_payload(topic="Python basics"):
    return {
        "topic": topic,
        "description": "Learn Python step by step.",
        "difficulty": "Beginner",
        "steps": [
            {
                "number": 1,
                "title": "Variables",
                "objective": "Use variables.",
                "mcq": [{"question": "Which is valid?", "options": ["x = 1", "1x = 1"], "answer": 0}],
            },
            {"number": 2, "title": "Loops", "objective": "Repeat work."},
        ],
    }


def interview_payload(count=2):
    questions = [
        {
            "id": f"q{i}",
            "text": f"Question {i}?",
            "category": "technical",
            "difficulty": "beginner",
            "modelAnswer": "A model answer.",
        }
        for i in range(1, count + 1)
    ]
    return {
        "config": {"category": "technical", "difficulty": "beginner", "role": "python", "count": count},
        "questions": questions,
    }
