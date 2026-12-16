"""Retrieval for RAG answers: passages, ranking, the vector cache and the /ai/retrieve endpoint."""
from dataclasses import replace

from app.config import get_settings
from app.database import SessionLocal
from app.models import Embedding
from app.services import embeddings as emb
from app.services import knowledge
from app.services.ai import AIError

from .conftest import journey_payload, register

TOPICS = ["learning rate", "gradient", "overfitting", "certificate", "loop", "variable", "interview", "compiler"]


def fake_vector(text: str) -> list[float]:
    """A tiny embedding: one dimension per topic word, so similar texts have similar vectors."""
    lower = text.lower()
    raw = [float(lower.count(word)) for word in TOPICS] + [0.05]
    return emb._normalise(raw)


def use_fake_embeddings(monkeypatch, calls=None):
    settings = replace(get_settings(), nvidia_api_key="nv-key")
    monkeypatch.setattr(emb, "get_settings", lambda: settings)
    monkeypatch.setattr(knowledge, "embeddings_enabled", lambda: True)
    monkeypatch.setattr(emb, "_memory", type(emb._memory)())

    def fake_call(texts, kind):
        if calls is not None:
            calls.append((kind, len(texts)))
        return [fake_vector(t) for t in texts]

    monkeypatch.setattr(emb, "_call", fake_call)


def gradient_journey():
    payload = journey_payload("Machine learning")
    payload["steps"][0]["title"] = "Gradient descent"
    payload["steps"][0]["lesson"] = {
        "overview": "Gradient descent finds good weights.",
        "sections": [
            {"heading": "The learning rate", "body": "The learning rate sets the step size of gradient descent. Too large overshoots."},
            {"heading": "Stopping", "body": "Stop when the loss stops falling."},
        ],
        "keyPoints": ["Gradient descent follows the slope downhill."],
        "faqs": [{"q": "Why a learning rate?", "a": "Without a learning rate the gradient step could be far too big."}],
    }
    payload["steps"][1]["title"] = "Overfitting"
    payload["steps"][1]["lesson"] = {"sections": [{"heading": "Overfitting", "body": "Overfitting means memorising the training data."}]}
    return payload


def test_lesson_passages_cover_every_part_of_a_lesson():
    lesson = gradient_journey()["steps"][0]["lesson"]
    passages = knowledge.lesson_passages(lesson, "j:1", "Lesson 1", "journey")
    titles = [p.title for p in passages]
    assert "Lesson 1: overview" in titles
    assert "Lesson 1: The learning rate" in titles
    assert "Lesson 1: key points" in titles
    assert "Lesson 1: Why a learning rate?" in titles


def test_long_text_is_split_into_readable_passages():
    text = " ".join(f"Sentence number {i} explains one more idea about the topic." for i in range(200))
    parts = knowledge._split(text)
    assert len(parts) > 1 and all(len(p) <= knowledge.MAX_PASSAGE_CHARS for p in parts)


def test_retrieve_finds_the_learners_lesson_and_not_other_users_journeys(client, monkeypatch):
    use_fake_embeddings(monkeypatch)
    ada = register(client)
    other = register(client, "bob@example.com", "Bob")
    journey_id = client.post("/api/v1/journeys", json=gradient_journey(), headers=ada).json()["id"]
    client.post("/api/v1/journeys", json=gradient_journey(), headers=other)

    body = {"query": "Why do we need a learning rate?", "scopes": ["journey"], "journeyId": journey_id, "step": 1}
    response = client.post("/api/v1/ai/retrieve", json=body, headers=ada)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["method"] == "embeddings"
    top = data["sources"][0]
    assert "learning rate" in top["text"].lower() and top["journeyId"] == journey_id and top["step"] == 1
    assert {s["journeyId"] for s in data["sources"]} == {journey_id}

    # Without a journey id every journey of this learner is searched, never another learner's.
    everything = client.post("/api/v1/ai/retrieve", json={"query": "overfitting", "scopes": ["journey"]}, headers=ada).json()
    assert everything["sources"] and {s["journeyId"] for s in everything["sources"]} == {journey_id}


def test_passage_vectors_are_stored_and_reused(client, headers, monkeypatch):
    calls: list = []
    use_fake_embeddings(monkeypatch, calls)
    client.post("/api/v1/journeys", json=gradient_journey(), headers=headers)
    body = {"query": "learning rate", "scopes": ["journey", "help"]}
    client.post("/api/v1/ai/retrieve", json=body, headers=headers)
    passages_embedded = sum(n for kind, n in calls if kind == "passage")
    assert passages_embedded > 0
    with SessionLocal() as db:
        assert db.query(Embedding).count() == passages_embedded

    # A new process (empty memory) reads the vectors from the database instead of embedding again.
    monkeypatch.setattr(emb, "_memory", type(emb._memory)())
    calls.clear()
    client.post("/api/v1/ai/retrieve", json={"query": "gradient", "scopes": ["journey", "help"]}, headers=headers)
    assert [kind for kind, _ in calls] == ["query"]


def test_retrieve_falls_back_to_keywords_when_embeddings_fail(client, headers, monkeypatch):
    monkeypatch.setattr(knowledge, "embeddings_enabled", lambda: True)

    def down(*_args):
        raise AIError("status 503")

    monkeypatch.setattr(knowledge, "embed_query", down)
    data = client.post("/api/v1/ai/retrieve", json={"query": "How do I earn a certificate?", "scopes": ["help"]}, headers=headers).json()
    assert data["method"] == "keywords"
    assert data["sources"][0]["title"] == "MindForge AI guide: Certificates"


def test_keyword_retrieval_without_any_ai_key(client, headers):
    data = client.post("/api/v1/ai/retrieve", json={"query": "mock interview two minutes per question", "scopes": ["help"]}, headers=headers).json()
    assert data["method"] == "keywords"
    assert data["sources"][0]["title"] == "MindForge AI guide: Mock interviews"


def test_unrelated_question_returns_no_sources(client, headers, monkeypatch):
    use_fake_embeddings(monkeypatch)
    client.post("/api/v1/journeys", json=gradient_journey(), headers=headers)
    data = client.post("/api/v1/ai/retrieve", json={"query": "zzz qqq", "scopes": ["journey"]}, headers=headers).json()
    assert data["sources"] == []


def test_the_current_lesson_ranks_higher(client, headers, monkeypatch):
    use_fake_embeddings(monkeypatch)
    payload = gradient_journey()
    # Both lessons mention overfitting equally; the learner is on lesson 1.
    payload["steps"][0]["lesson"]["sections"].append({"heading": "Overfitting", "body": "Overfitting means memorising the training data."})
    journey_id = client.post("/api/v1/journeys", json=payload, headers=headers).json()["id"]
    body = {"query": "overfitting", "scopes": ["journey"], "journeyId": journey_id, "step": 1}
    data = client.post("/api/v1/ai/retrieve", json=body, headers=headers).json()
    assert data["sources"][0]["step"] == 1


def test_retrieve_needs_sign_in_and_valid_scopes(client, headers):
    assert client.post("/api/v1/ai/retrieve", json={"query": "x", "scopes": ["help"]}).status_code == 401
    assert client.post("/api/v1/ai/retrieve", json={"query": "x", "scopes": ["secrets"]}, headers=headers).status_code == 422
    assert client.post("/api/v1/ai/retrieve", json={"query": "", "scopes": ["help"]}, headers=headers).status_code == 422


def test_course_and_interview_sources_are_searchable(client, headers):
    with SessionLocal() as db:
        passages = knowledge.gather(db, "nobody", ["course", "interview", "help"])
    kinds = {p.kind for p in passages}
    assert "help" in kinds
    assert all(p.text for p in passages)
