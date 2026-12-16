"""AI translation with the shared database cache. No real network calls."""
import json

import pytest

from app.services import translation
from app.services.ai import AIError, AIUnavailable


def fake_model(calls):
    """Translates by adding a [ta] prefix, and records what was sent."""
    def fake_complete(system, messages, max_tokens):
        texts = json.loads(messages[0]["content"][messages[0]["content"].index("["):])
        calls.append(texts)
        return "Here you go:\n" + json.dumps([f"[ta] {t}" for t in texts], ensure_ascii=False)
    return fake_complete


def test_translates_keeps_spaces_skips_numbers_and_caches(client, headers, monkeypatch):
    calls = []
    monkeypatch.setattr(translation, "complete", fake_model(calls))
    body = {"language": "Tamil", "texts": ["Submit", "  Next lesson ", "42", "7/10", "", "Submit"]}
    response = client.post("/api/v1/ai/translate", json=body, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["translations"] == ["[ta] Submit", "  [ta] Next lesson ", "42", "7/10", "", "[ta] Submit"]
    assert calls == [["Next lesson", "Submit"]]  # each text once; numbers never sent

    # Second time everything comes from the database.
    again = client.post("/api/v1/ai/translate", json=body, headers=headers)
    assert again.json() == response.json() and len(calls) == 1
    # Another language is translated separately.
    client.post("/api/v1/ai/translate", json={"language": "Hindi", "texts": ["Submit"]}, headers=headers)
    assert len(calls) == 2


def test_large_requests_are_split_into_batches(monkeypatch, client, headers):
    calls = []
    monkeypatch.setattr(translation, "complete", fake_model(calls))
    texts = [f"Item number {i}" for i in range(95)]
    response = client.post("/api/v1/ai/translate", json={"language": "French", "texts": texts}, headers=headers)
    assert response.json()["translations"][94] == "[ta] Item number 94"
    assert len(calls) == -(-95 // translation.BATCH_ITEMS) and max(len(c) for c in calls) <= translation.BATCH_ITEMS


def test_a_bad_reply_leaves_those_texts_in_english(monkeypatch, client, headers):
    def broken(system, messages, max_tokens):
        texts = json.loads(messages[0]["content"][messages[0]["content"].index("["):])
        if "Broken text" in texts:
            raise AIError("not JSON")
        return json.dumps([f"[fr] {t}" for t in texts])

    monkeypatch.setattr(translation, "complete", broken)
    response = client.post("/api/v1/ai/translate", json={"language": "French", "texts": ["Good text", "Broken text"]}, headers=headers)
    assert response.json()["translations"] == ["[fr] Good text", "Broken text"]
    assert response.json()["missing"] == [1]
    # The failed text was not cached, so it is tried again next time.
    monkeypatch.setattr(translation, "complete", fake_model([]))
    retry = client.post("/api/v1/ai/translate", json={"language": "French", "texts": ["Broken text"]}, headers=headers)
    assert retry.json()["translations"] == ["[ta] Broken text"]


def test_refuses_unknown_languages_and_needs_sign_in(client, headers):
    assert client.post("/api/v1/ai/translate", json={"language": "Klingon", "texts": ["Hi"]}, headers=headers).status_code == 422
    assert client.post("/api/v1/ai/translate", json={"language": "Tamil", "texts": ["Hi"]}).status_code == 401


def test_says_503_without_ai(monkeypatch, client, headers):
    def off(*_):
        raise AIUnavailable("off")

    monkeypatch.setattr(translation, "complete", off)
    assert client.post("/api/v1/ai/translate", json={"language": "Tamil", "texts": ["Hello there"]}, headers=headers).status_code == 503


@pytest.mark.parametrize("reply", ["no array here", '["only one"]', "[1, 2]"])
def test_rejects_a_reply_that_does_not_match(monkeypatch, reply):
    monkeypatch.setattr(translation, "complete", lambda *_: reply)
    with pytest.raises(AIError):
        translation._ask("Tamil", ["One", "Two"])


def test_english_given_back_is_not_a_tamil_translation(monkeypatch, client, headers):
    """A model that returns the English unchanged has not translated it: report it, do not cache it."""
    def echo(system, messages, max_tokens):
        texts = json.loads(messages[0]["content"][messages[0]["content"].index("["):])
        return json.dumps([t if t == "Machine learning" else f"[ta] {t}" for t in texts])

    monkeypatch.setattr(translation, "complete", echo)
    body = {"language": "Tamil", "texts": ["Machine learning", "Deep dive"]}
    data = client.post("/api/v1/ai/translate", json=body, headers=headers).json()
    assert data["translations"] == ["Machine learning", "[ta] Deep dive"] and data["missing"] == [0]

    # Next time a working translation replaces it and is cached.
    monkeypatch.setattr(translation, "complete", fake_model([]))
    data = client.post("/api/v1/ai/translate", json=body, headers=headers).json()
    assert data["translations"][0] == "[ta] Machine learning" and data["missing"] == []


def test_an_old_untranslated_cache_entry_is_replaced(monkeypatch, client, headers):
    from app.database import SessionLocal
    from app.models import Translation

    with SessionLocal() as db:
        db.add(Translation(language="Hindi", source_hash=translation._key("Deep learning"), source="Deep learning", translated="Deep learning"))
        db.commit()
    monkeypatch.setattr(translation, "complete", fake_model([]))
    data = client.post("/api/v1/ai/translate", json={"language": "Hindi", "texts": ["Deep learning"]}, headers=headers).json()
    assert data["translations"] == ["[ta] Deep learning"]
    with SessionLocal() as db:
        assert db.get(Translation, ("Hindi", translation._key("Deep learning"))).translated == "[ta] Deep learning"


def test_indian_scripts_get_room_for_longer_output(monkeypatch):
    budgets = {}

    def record(system, messages, max_tokens):
        budgets[messages[0]["content"].split("into ")[1].split(".")[0]] = max_tokens
        texts = json.loads(messages[0]["content"][messages[0]["content"].index("["):])
        return json.dumps([f"x {t}" for t in texts])

    monkeypatch.setattr(translation, "complete", record)
    text = ["word " * 200]
    translation._translate_batch("Tamil", text)
    translation._translate_batch("French", text)
    assert budgets["Tamil"] > 2 * budgets["French"]
