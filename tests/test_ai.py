"""AI endpoints: the server holds the key, and the calls are made without a real network request."""
from dataclasses import replace

import pytest

from app.config import get_settings
from app.services import ai as ai_service
from app.services.ai import AIError, AIUnavailable

PAYLOAD = {
    "system": "You are a tutor.",
    "messages": [{"role": "user", "content": "What is a list?"}],
    "maxTokens": 300,
}


def test_status_is_off_without_a_key(client, headers, monkeypatch):
    monkeypatch.setattr("app.routers.ai.ai_enabled", lambda: False)
    response = client.get("/api/v1/ai/status", headers=headers)
    assert response.status_code == 200
    assert response.json() == {"enabled": False, "decisionEnabled": False}


def test_status_is_on_with_a_key(client, headers, monkeypatch):
    monkeypatch.setattr("app.routers.ai.ai_enabled", lambda: True)
    assert client.get("/api/v1/ai/status", headers=headers).json() == {"enabled": True, "decisionEnabled": False}


def test_messages_return_the_model_text(client, headers, monkeypatch):
    seen = {}

    def fake_complete(system, messages, max_tokens):
        seen.update(system=system, messages=messages, max_tokens=max_tokens)
        return "A list is ordered and changeable."

    monkeypatch.setattr("app.routers.ai.complete", fake_complete)
    response = client.post("/api/v1/ai/messages", json=PAYLOAD, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {"text": "A list is ordered and changeable."}
    assert seen["system"] == "You are a tutor."
    assert seen["messages"] == [{"role": "user", "content": "What is a list?"}]
    assert seen["max_tokens"] == 300


def test_messages_say_503_when_ai_is_not_configured(client, headers, monkeypatch):
    def unavailable(*_args):
        raise AIUnavailable("not configured")

    monkeypatch.setattr("app.routers.ai.complete", unavailable)
    response = client.post("/api/v1/ai/messages", json=PAYLOAD, headers=headers)
    assert response.status_code == 503


def test_messages_say_502_when_the_upstream_fails(client, headers, monkeypatch):
    def failing(*_args):
        raise AIError("status 500")

    monkeypatch.setattr("app.routers.ai.complete", failing)
    response = client.post("/api/v1/ai/messages", json=PAYLOAD, headers=headers)
    assert response.status_code == 502


def test_messages_need_sign_in(client):
    assert client.post("/api/v1/ai/messages", json=PAYLOAD).status_code == 401
    assert client.get("/api/v1/ai/status").status_code == 401


@pytest.mark.parametrize(
    "change",
    [
        {"maxTokens": 5000},
        {"messages": []},
        {"messages": [{"role": "system", "content": "x"}]},
    ],
)
def test_messages_reject_bad_input(client, headers, monkeypatch, change):
    monkeypatch.setattr("app.routers.ai.complete", lambda *_: "unused")
    response = client.post("/api/v1/ai/messages", json={**PAYLOAD, **change}, headers=headers)
    assert response.status_code == 422


def test_service_sends_the_key_to_anthropic_only_on_the_server(monkeypatch):
    sent = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": " there"}]}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, body=json)
        return FakeResponse()

    monkeypatch.setattr(ai_service, "get_settings", lambda: replace(get_settings(), anthropic_api_key="test-key", anthropic_model="test-model"))
    monkeypatch.setattr(ai_service.httpx, "post", fake_post)

    text = ai_service.complete("sys", [{"role": "user", "content": "hi"}], 100)
    assert text == "Hello there"
    assert sent["url"] == "https://api.anthropic.com/v1/messages"
    assert sent["headers"]["x-api-key"] == "test-key"
    assert sent["body"]["model"] == "test-model"
    assert sent["body"]["max_tokens"] == 100


DECISION_PAYLOAD = {
    "state": "Task: clean up inactive accounts before the quarterly report.",
    "questions": {"safe_to_run": {"type": "bool", "instructions": "Is this safe to run?", "criteria": {"true": "Reversible", "false": "Destructive"}}},
}


def test_decision_needs_sign_in(client):
    assert client.post("/api/v1/ai/decisions", json=DECISION_PAYLOAD).status_code == 401


def test_decision_returns_the_service_answer(client, headers, monkeypatch):
    monkeypatch.setattr("app.routers.ai.decide", lambda state, questions: {"safe_to_run": False})
    response = client.post("/api/v1/ai/decisions", json=DECISION_PAYLOAD, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {"safe_to_run": False}


def test_decision_says_503_when_not_configured(client, headers, monkeypatch):
    from app.services.ai import AIUnavailable

    def unavailable(*_args):
        raise AIUnavailable("not configured")

    monkeypatch.setattr("app.routers.ai.decide", unavailable)
    assert client.post("/api/v1/ai/decisions", json=DECISION_PAYLOAD, headers=headers).status_code == 503


def test_decision_service_sends_the_request_with_the_key(monkeypatch):
    from app.services import decisions

    sent = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"safe_to_run": False}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, body=json)
        return FakeResponse()

    monkeypatch.setattr(decisions, "get_settings", lambda: replace(get_settings(), nvidia_api_key="test-nvidia-key", nvidia_decision_model="test-model"))
    monkeypatch.setattr(decisions.httpx, "post", fake_post)

    result = decisions.decide(DECISION_PAYLOAD["state"], DECISION_PAYLOAD["questions"])
    assert result == {"safe_to_run": False}
    assert sent["url"] == "https://integrate.api.nvidia.com/v1/systemone"
    assert sent["headers"]["Authorization"] == "Bearer test-nvidia-key"
    assert sent["body"] == {"model": "test-model", "state": DECISION_PAYLOAD["state"], "questions": DECISION_PAYLOAD["questions"]}


def test_decision_service_refuses_without_a_key(monkeypatch):
    from app.services import decisions
    from app.services.ai import AIUnavailable

    monkeypatch.setattr(decisions, "get_settings", lambda: replace(get_settings(), nvidia_api_key=""))
    try:
        decisions.decide("x", {"q": {}})
    except AIUnavailable:
        return
    raise AssertionError("expected AIUnavailable")


def _fake_systemone_reply(score_index):
    def reply(url, headers, json, timeout):
        class Reply:
            status_code = 200

            def json(self):
                answers = {name: {"type": "score", "score": score_index} for name in json["questions"]}
                return {"model": json["model"], "answers": answers}

        return Reply()

    return reply


def test_score_answer_maps_the_model_reply_to_ratings(monkeypatch):
    from app.services import decisions

    monkeypatch.setattr(decisions, "get_settings", lambda: replace(get_settings(), nvidia_api_key="k", nvidia_decision_model="m"))
    monkeypatch.setattr(decisions.httpx, "post", _fake_systemone_reply(6.4))
    question = {"id": "q1", "text": "What is a list?", "category": "technical", "modelAnswer": "An ordered mutable sequence."}

    result = decisions.score_answer(question, "An ordered, mutable collection.")
    assert decisions.DECISIONS_URL.endswith("/v1/systemone")
    assert result["relevance"] == 7 and result["accuracy"] == 7 and result["completeness"] == 7 and result["clarity"] == 7
    assert result["overall"] == 7
    assert result["strongerExample"] == "An ordered mutable sequence."


def test_score_answer_skips_accuracy_for_non_technical(monkeypatch):
    from app.services import decisions

    monkeypatch.setattr(decisions, "get_settings", lambda: replace(get_settings(), nvidia_api_key="k", nvidia_decision_model="m"))
    monkeypatch.setattr(decisions.httpx, "post", _fake_systemone_reply(2))
    question = {"id": "q1", "text": "Tell me about you.", "category": "behavioural", "modelAnswer": ""}
    assert decisions.score_answer(question, "I work hard.")["accuracy"] is None


def test_score_answer_rejects_a_bad_reply(monkeypatch):
    from app.services import decisions

    class Reply:
        status_code = 200

        def json(self):
            return {"answers": {}}

    monkeypatch.setattr(decisions, "get_settings", lambda: replace(get_settings(), nvidia_api_key="k"))
    monkeypatch.setattr(decisions.httpx, "post", lambda *a, **k: Reply())
    with pytest.raises(AIError):
        decisions.score_answer({"id": "q1", "text": "x", "category": "technical"}, "answer")


def test_interview_submit_uses_the_ai_scores(client, headers, monkeypatch):
    from app.routers import interviews
    from tests.conftest import interview_payload

    monkeypatch.setattr(interviews, "decision_enabled", lambda: True)
    monkeypatch.setattr(interviews, "score_answer", lambda q, text: {
        "relevance": 8, "accuracy": 8, "completeness": 8, "clarity": 8, "overall": 8,
        "strengths": [], "missingConcepts": [], "suggestions": [], "strongerExample": "x",
    })
    interview_id = client.post("/api/v1/interviews", headers=headers, json=interview_payload(1)).json()["id"]
    url = f"/api/v1/interviews/{interview_id}"
    client.patch(url, headers=headers, json={"answers": [{"questionId": "q1", "text": "A real answer.", "timedOut": False}]})
    body = client.post(f"{url}/submit", headers=headers).json()
    assert body["evaluator"] == "ai"
    assert body["answers"][0]["evaluation"]["overall"] == 8


def test_interview_submit_falls_back_to_mock_when_the_model_fails(client, headers, monkeypatch):
    from app.routers import interviews
    from tests.conftest import interview_payload

    def broken(q, text):
        raise AIError("down")

    monkeypatch.setattr(interviews, "decision_enabled", lambda: True)
    monkeypatch.setattr(interviews, "score_answer", broken)
    interview_id = client.post("/api/v1/interviews", headers=headers, json=interview_payload(1)).json()["id"]
    url = f"/api/v1/interviews/{interview_id}"
    client.patch(url, headers=headers, json={"answers": [{"questionId": "q1", "text": "A real answer.", "timedOut": False}]})
    body = client.post(f"{url}/submit", headers=headers).json()
    assert body["evaluator"] == "mock"
    assert body["completedAt"]


GRADE_PAYLOAD = {
    "taskTitle": "Write a function that reverses a string.",
    "criteria": ["The code runs without errors", "It returns the correct result"],
    "submission": "def reverse_string(s):\n    return s[::-1]",
    "format": "code",
    "runOutput": "olleh",
}


def test_grade_needs_sign_in(client):
    assert client.post("/api/v1/ai/grade", json=GRADE_PAYLOAD).status_code == 401


def test_grade_returns_the_marks(client, headers, monkeypatch):
    monkeypatch.setattr("app.routers.ai.grade_submission", lambda *a: {"score": 8, "criteria": [True, False], "feedback": "1 of 2 criteria met."})
    response = client.post("/api/v1/ai/grade", json=GRADE_PAYLOAD, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {"score": 8, "criteria": [True, False], "feedback": "1 of 2 criteria met."}


def test_grade_rejects_screenshots(client, headers):
    response = client.post("/api/v1/ai/grade", json={**GRADE_PAYLOAD, "format": "screenshot"}, headers=headers)
    assert response.status_code == 422


def test_grade_says_503_when_not_configured(client, headers, monkeypatch):
    from app.services.ai import AIUnavailable

    def unavailable(*_args):
        raise AIUnavailable("not configured")

    monkeypatch.setattr("app.routers.ai.grade_submission", unavailable)
    assert client.post("/api/v1/ai/grade", json=GRADE_PAYLOAD, headers=headers).status_code == 503


def test_status_reports_the_decision_model(client, headers, monkeypatch):
    monkeypatch.setattr("app.routers.ai.decision_enabled", lambda: True)
    monkeypatch.setattr("app.routers.ai.ai_enabled", lambda: False)
    assert client.get("/api/v1/ai/status", headers=headers).json() == {"enabled": False, "decisionEnabled": True}


def test_grading_maps_model_ratings_to_criteria_and_score(monkeypatch):
    from app.services import decisions

    monkeypatch.setattr(decisions, "get_settings", lambda: replace(get_settings(), nvidia_api_key="k", nvidia_decision_model="m"))
    # Rating index 7 maps to rating 8, which meets the pass mark. Index 2 maps to rating 3, which does not.
    replies = iter([7, 2])

    class Reply:
        status_code = 200

        def json(self):
            return {"answers": {name: {"type": "score", "score": next(replies)} for name in ["criterion_1", "criterion_2"]}}

    monkeypatch.setattr(decisions.httpx, "post", lambda *a, **k: Reply())
    result = decisions.grade_submission("Task", ["c1", "c2"], "answer", "text", None)
    assert result["criteria"] == [True, False]
    assert result["score"] == 5  # mean rating (8 + 3) / 2 = 5.5, rounds to 6, minus 1
    assert result["feedback"] == "1 of 2 criteria met."


def test_grading_refuses_screenshots_without_calling_the_model(monkeypatch):
    from app.services import decisions

    monkeypatch.setattr(decisions.httpx, "post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not be called")))
    with pytest.raises(AIError):
        decisions.grade_submission("Task", ["c1"], "data:image/png;base64,xx", "screenshot", None)
