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
    assert len(calls) == 3 and max(len(c) for c in calls) <= translation.BATCH_ITEMS


def test_a_bad_reply_leaves_those_texts_in_english(monkeypatch, client, headers):
    def broken(system, messages, max_tokens):
        texts = json.loads(messages[0]["content"][messages[0]["content"].index("["):])
        if "Broken text" in texts:
            raise AIError("not JSON")
        return json.dumps([f"[fr] {t}" for t in texts])

    monkeypatch.setattr(translation, "complete", broken)
    response = client.post("/api/v1/ai/translate", json={"language": "French", "texts": ["Good text", "Broken text"]}, headers=headers)
    assert response.json()["translations"] == ["[fr] Good text", "Broken text"]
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
