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
    assert response.json() == {"enabled": False, "decisionEnabled": False, "visionEnabled": False}


def test_status_is_on_with_a_key(client, headers, monkeypatch):
    monkeypatch.setattr("app.routers.ai.ai_enabled", lambda: True)
    assert client.get("/api/v1/ai/status", headers=headers).json() == {"enabled": True, "decisionEnabled": False, "visionEnabled": False}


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
        {"maxTokens": 9000},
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



def _nvidia_only(monkeypatch, content="Hi! What would you like to learn?"):
    sent = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"role": "assistant", "content": content}}]}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, body=json)
        return FakeResponse()

    settings = replace(get_settings(), anthropic_api_key="", nvidia_api_key="nv-key", nvidia_chat_model="chat-model", nvidia_vision_model="vision-model")
    monkeypatch.setattr(ai_service, "get_settings", lambda: settings)
    monkeypatch.setattr(ai_service.httpx, "post", fake_post)
    return sent


def test_service_uses_the_nvidia_chat_model_without_an_anthropic_key(monkeypatch):
    sent = _nvidia_only(monkeypatch)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello."},
        {"role": "user", "content": [{"type": "text", "text": "What is"}, {"type": "text", "text": "a list?"}]},
    ]
    assert ai_service.complete("sys", messages, 200) == "Hi! What would you like to learn?"
    assert sent["url"] == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer nv-key"
    assert sent["body"]["model"] == "chat-model"
    assert sent["body"]["max_tokens"] == 200
    assert sent["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["body"]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello."},
        {"role": "user", "content": "What is\na list?"},
    ]
    assert ai_service.ai_enabled() is True
    assert ai_service.vision_enabled() is True


def test_nvidia_chat_strips_reasoning(monkeypatch):
    _nvidia_only(monkeypatch, content="<think>The student greets me.</think>\nHello!")
    assert ai_service.complete("", [{"role": "user", "content": "hi"}], 50) == "Hello!"


def test_nvidia_chat_rejects_an_empty_answer(monkeypatch):
    _nvidia_only(monkeypatch, content="")
    with pytest.raises(AIError):
        ai_service.complete("", [{"role": "user", "content": "hi"}], 50)


def test_images_go_to_the_nvidia_vision_model(monkeypatch):
    sent = _nvidia_only(monkeypatch)
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    text = {"type": "text", "text": "Does this show a chart?"}
    ai_service.complete("", [{"role": "user", "content": [image, text]}], 50)
    assert sent["body"]["model"] == "vision-model"
    assert sent["body"]["messages"] == [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "Does this show a chart?"},
        ]},
    ]


def test_complete_is_unavailable_without_any_key(monkeypatch):
    monkeypatch.setattr(ai_service, "get_settings", lambda: replace(get_settings(), anthropic_api_key="", nvidia_api_key=""))
    with pytest.raises(AIUnavailable):
        ai_service.complete("", [{"role": "user", "content": "hi"}], 50)
    assert ai_service.ai_enabled() is False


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
    assert client.get("/api/v1/ai/status", headers=headers).json() == {"enabled": False, "decisionEnabled": True, "visionEnabled": False}


def _grade_with_replies(monkeypatch, yes_probabilities):
    """Marks a submission with the decision model answering each criterion with these P(yes)."""
    from app.services import decisions

    monkeypatch.setattr(decisions, "get_settings", lambda: replace(get_settings(), nvidia_api_key="k", nvidia_decision_model="m"))
    sent = {}

    class Reply:
        status_code = 200

        def json(self):
            return {
                "answers": {
                    f"criterion_{i + 1}": {"type": "choice", "choice": "yes" if p >= 0.5 else "no", "probabilities": {"yes": p, "no": 1 - p}}
                    for i, p in enumerate(yes_probabilities)
                }
            }

    def post(url, json, **kwargs):
        sent.update(json)
        return Reply()

    monkeypatch.setattr(decisions.httpx, "post", post)
    criteria = [f"c{i + 1}" for i in range(len(yes_probabilities))]
    return decisions.grade_submission("Task", criteria, "answer", "text", None), sent


def test_grading_asks_a_yes_or_no_question_per_criterion(monkeypatch):
    _, sent = _grade_with_replies(monkeypatch, [0.99, 0.01])
    assert set(sent["questions"]) == {"criterion_1", "criterion_2"}
    for question in sent["questions"].values():
        assert question["type"] == "choice"
        assert set(question["criteria"]) == {"yes", "no"}


def test_work_that_meets_every_criterion_scores_full_marks(monkeypatch):
    result, _ = _grade_with_replies(monkeypatch, [0.99, 0.98])
    assert result == {"score": 10, "criteria": [True, True], "feedback": "2 of 2 criteria met."}


def test_grading_maps_yes_probabilities_to_criteria_and_score(monkeypatch):
    result, _ = _grade_with_replies(monkeypatch, [0.99, 0.01])
    assert result["criteria"] == [True, False]
    assert result["score"] == 5  # ten times the average P(yes): 10 * (0.99 + 0.01) / 2
    assert result["feedback"] == "1 of 2 criteria met."


def test_unrelated_work_scores_zero(monkeypatch):
    result, _ = _grade_with_replies(monkeypatch, [0.0, 0.01])
    assert result["score"] == 0 and result["criteria"] == [False, False]


def test_grading_refuses_screenshots_without_calling_the_model(monkeypatch):
    from app.services import decisions

    monkeypatch.setattr(decisions.httpx, "post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not be called")))
    with pytest.raises(AIError):
        decisions.grade_submission("Task", ["c1"], "data:image/png;base64,xx", "screenshot", None)


MENTOR_PAYLOAD = {
    "question": "Why do we need loops?",
    "lessonTitle": "Variables in Python",
    "passages": {"p1": "What a variable is.", "p2": "Loops repeat a block of code."},
}


def test_mentor_needs_sign_in(client):
    assert client.post("/api/v1/ai/mentor", json=MENTOR_PAYLOAD).status_code == 401


def test_mentor_returns_the_chosen_passage(client, headers, monkeypatch):
    monkeypatch.setattr("app.routers.ai.pick_passage", lambda q, t, p: {"choice": "p2", "probability": 0.98})
    response = client.post("/api/v1/ai/mentor", json=MENTOR_PAYLOAD, headers=headers)
    assert response.status_code == 200, response.text
    assert response.json() == {"choice": "p2", "probability": 0.98}


def test_mentor_says_503_when_not_configured(client, headers):
    # Test setup blanks NVIDIA_API_KEY, so the real service is never called.
    assert client.post("/api/v1/ai/mentor", json=MENTOR_PAYLOAD, headers=headers).status_code == 503


def test_mentor_rejects_too_many_or_empty_passages(client, headers):
    many = {f"p{i}": "text" for i in range(31)}
    assert client.post("/api/v1/ai/mentor", json={**MENTOR_PAYLOAD, "passages": many}, headers=headers).status_code == 422
    assert client.post("/api/v1/ai/mentor", json={**MENTOR_PAYLOAD, "passages": {}}, headers=headers).status_code == 422


def _fake_choice_reply(choice, probabilities):
    class Reply:
        status_code = 200

        def json(self):
            return {"answers": {"best_passage": {"type": "choice", "choice": choice, "confidence": 0.9, "probabilities": probabilities}}}

    return lambda *a, **k: Reply()


def test_pick_passage_sends_a_choice_question_and_reads_the_answer(monkeypatch):
    from app.services import decisions

    sent = {}

    def fake_post(url, headers, json, timeout):
        sent["body"] = json
        return _fake_choice_reply("p2", {"p1": 0.1, "p2": 0.9})()

    monkeypatch.setattr(decisions, "get_settings", lambda: replace(get_settings(), nvidia_api_key="k", nvidia_decision_model="m"))
    monkeypatch.setattr(decisions.httpx, "post", fake_post)
    result = decisions.pick_passage("Why loops?", "Variables", {"p1": "a", "p2": "b"})
    assert result == {"choice": "p2", "probability": 0.9}
    question = sent["body"]["questions"]["best_passage"]
    assert question["type"] == "choice"
    assert question["criteria"] == {"p1": "a", "p2": "b", "none": decisions.NO_PASSAGE_TEXT}


def test_pick_passage_can_answer_none(monkeypatch):
    from app.services import decisions

    monkeypatch.setattr(decisions, "get_settings", lambda: replace(get_settings(), nvidia_api_key="k"))
    monkeypatch.setattr(decisions.httpx, "post", _fake_choice_reply("none", {"p1": 0.02, "none": 0.98}))
    assert decisions.pick_passage("How do I bake a cake?", "t", {"p1": "a"}) == {"choice": "none", "probability": 0.98}


def test_mentor_rejects_the_reserved_none_id(client, headers, monkeypatch):
    from app.services import decisions

    monkeypatch.setattr(decisions, "decision_enabled", lambda: True)
    response = client.post("/api/v1/ai/mentor", json={**MENTOR_PAYLOAD, "passages": {"none": "x"}}, headers=headers)
    assert response.status_code == 422


def test_pick_passage_rejects_a_choice_that_was_not_offered(monkeypatch):
    from app.services import decisions

    monkeypatch.setattr(decisions, "get_settings", lambda: replace(get_settings(), nvidia_api_key="k"))
    monkeypatch.setattr(decisions.httpx, "post", _fake_choice_reply("p9", {"p9": 1.0}))
    with pytest.raises(AIError):
        decisions.pick_passage("q", "t", {"p1": "a"})


def test_nvidia_chat_falls_back_to_the_next_model(monkeypatch):
    tried = []

    class Down:
        status_code = 400

    class Up:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "Good day."}}]}

    def fake_post(url, headers, json, timeout):
        tried.append(json["model"])
        return Down() if json["model"] == "first" else Up()

    settings = replace(get_settings(), anthropic_api_key="", nvidia_api_key="nv-key", nvidia_chat_model="first, second")
    monkeypatch.setattr(ai_service, "get_settings", lambda: settings)
    monkeypatch.setattr(ai_service.httpx, "post", fake_post)
    monkeypatch.setattr(ai_service, "_failed_at", {})

    assert ai_service.complete("", [{"role": "user", "content": "hi"}], 50) == "Good day."
    assert tried == ["first", "second"]
    # The model that just failed is tried last on the next call.
    tried.clear()
    assert ai_service.complete("", [{"role": "user", "content": "hi"}], 50) == "Good day."
    assert tried == ["second"]


def test_stream_sends_the_answer_in_pieces(client, headers, monkeypatch):
    seen = {}

    def fake_stream(system, messages, max_tokens):
        seen.update(system=system, messages=messages, max_tokens=max_tokens)
        return iter(["Over", "fitting ", "is ..."])

    monkeypatch.setattr("app.routers.ai.stream", fake_stream)
    response = client.post("/api/v1/ai/messages/stream", json=PAYLOAD, headers=headers)
    assert response.status_code == 200
    assert response.text == "Overfitting is ..."
    assert response.headers["content-type"].startswith("text/plain")
    assert seen["messages"] == [{"role": "user", "content": "What is a list?"}]


def test_stream_says_502_before_starting_when_the_model_is_down(client, headers, monkeypatch):
    def down(*_args):
        raise AIError("status 400")

    monkeypatch.setattr("app.routers.ai.stream", down)
    assert client.post("/api/v1/ai/messages/stream", json=PAYLOAD, headers=headers).status_code == 502
    assert client.post("/api/v1/ai/messages/stream", json=PAYLOAD).status_code == 401


def test_nvidia_stream_reads_the_pieces_and_skips_a_failed_model(monkeypatch):
    tried = []

    class FakeResponse:
        def __init__(self, status_code):
            self.status_code = status_code

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}'
            yield ""
            yield 'data: {"choices":[{"delta":{"content":"Hel"}}]}'
            yield 'data: {"choices":[{"delta":{"content":"lo"}}]}'
            yield "data: [DONE]"

        def close(self):
            pass

    class FakeClient:
        def __init__(self, timeout):
            pass

        def build_request(self, method, url, headers, json):
            return json

        def send(self, body, stream):
            tried.append(body["model"])
            assert body["stream"] is True
            return FakeResponse(400 if body["model"] == "first" else 200)

        def close(self):
            pass

    settings = replace(get_settings(), anthropic_api_key="", nvidia_api_key="nv-key", nvidia_chat_model="first,second")
    monkeypatch.setattr(ai_service, "get_settings", lambda: settings)
    monkeypatch.setattr(ai_service.httpx, "Client", FakeClient)
    monkeypatch.setattr(ai_service, "_failed_at", {})
    assert "".join(ai_service.stream("sys", [{"role": "user", "content": "hi"}], 100)) == "Hello"
    assert tried == ["first", "second"]


def test_nvidia_stream_skips_a_model_that_sends_nothing(monkeypatch):
    tried = []

    class FakeResponse:
        status_code = 200

        def __init__(self, model):
            self.model = model

        def iter_lines(self):
            if self.model == "silent":
                yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}'
            else:
                yield 'data: {"choices":[{"delta":{"content":"Vanakam!"}}]}'
            yield "data: [DONE]"

        def close(self):
            pass

    class FakeClient:
        def __init__(self, timeout):
            pass

        def build_request(self, method, url, headers, json):
            return json

        def send(self, body, stream):
            tried.append(body["model"])
            return FakeResponse(body["model"])

        def close(self):
            pass

    failed = {}
    settings = replace(get_settings(), anthropic_api_key="", nvidia_api_key="nv-key", nvidia_chat_model="silent,backup")
    monkeypatch.setattr(ai_service, "get_settings", lambda: settings)
    monkeypatch.setattr(ai_service.httpx, "Client", FakeClient)
    monkeypatch.setattr(ai_service, "_failed_at", failed)
    assert "".join(ai_service.stream("sys", [{"role": "user", "content": "vanakam"}], 100)) == "Vanakam!"
    assert tried == ["silent", "backup"] and "silent" in failed


def test_nvidia_stream_says_so_when_every_model_sends_nothing(monkeypatch):
    class FakeResponse:
        status_code = 200

        def iter_lines(self):
            yield "data: [DONE]"

        def close(self):
            pass

    class FakeClient:
        def __init__(self, timeout):
            pass

        def build_request(self, method, url, headers, json):
            return json

        def send(self, body, stream):
            return FakeResponse()

        def close(self):
            pass

    settings = replace(get_settings(), anthropic_api_key="", nvidia_api_key="nv-key", nvidia_chat_model="a,b")
    monkeypatch.setattr(ai_service, "get_settings", lambda: settings)
    monkeypatch.setattr(ai_service.httpx, "Client", FakeClient)
    monkeypatch.setattr(ai_service, "_failed_at", {})
    with pytest.raises(AIError):
        ai_service.stream("sys", [{"role": "user", "content": "hi"}], 100)


def test_messages_accept_a_long_conversation_and_long_instructions(client, headers, monkeypatch):
    # Nova sends up to 40 earlier messages plus the new question, with the whole lesson in its instructions.
    monkeypatch.setattr("app.routers.ai.stream", lambda *_: iter(["ok"]))
    conversation = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"message {i}"} for i in range(41)]
    body = {"system": "x" * 50000, "messages": conversation, "maxTokens": 3000}
    assert client.post("/api/v1/ai/messages/stream", json=body, headers=headers).status_code == 200
