"""AI evaluation of mock interviews with the chat model. No real network calls."""
import pytest

from app.routers import interviews
from app.services import interview_ai
from app.services.ai import AIError
from tests.conftest import interview_payload

QUESTION = {"id": "q1", "text": "What is a list?", "category": "technical", "difficulty": "beginner", "modelAnswer": "An ordered, mutable sequence."}


def test_evaluation_reads_the_model_json(monkeypatch):
    reply = '```json\n{"relevance": 9, "accuracy": 8.6, "completeness": 12, "clarity": -1, "strengths": ["Precise", " "], "missingConcepts": ["Mutability"], "suggestions": ["Give an example"], "strongerExample": "A list is ..."}\n```'
    seen = {}

    def fake_complete(system, messages, max_tokens):
        seen["prompt"] = messages[0]["content"]
        return reply

    monkeypatch.setattr(interview_ai, "complete", fake_complete)
    result = interview_ai.ai_evaluate_answer(QUESTION, "A list holds items in order.", False)
    assert result["relevance"] == 9 and result["accuracy"] == 9
    assert result["completeness"] == 10 and result["clarity"] == 0  # clamped to 0-10
    assert result["overall"] == round((9 + 9 + 10 + 0) / 4)
    assert result["strengths"] == ["Precise"]
    assert result["missingConcepts"] == ["Mutability"]
    assert result["strongerExample"] == "A list is ..."
    assert "What is a list?" in seen["prompt"] and "A list holds items in order." in seen["prompt"]


def test_evaluation_has_no_accuracy_for_non_technical_questions(monkeypatch):
    monkeypatch.setattr(interview_ai, "complete", lambda *_: '{"relevance": 6, "accuracy": 9, "completeness": 6, "clarity": 6, "strongerExample": ""}')
    result = interview_ai.ai_evaluate_answer({**QUESTION, "category": "hr"}, "I like teams.", False)
    assert result["accuracy"] is None
    assert result["overall"] == 6
    assert result["strongerExample"] == QUESTION["modelAnswer"]  # falls back to the question bank answer


@pytest.mark.parametrize("reply", ["Sorry, I cannot.", '{"relevance": "high"}', "[1, 2]"])
def test_evaluation_rejects_an_unreadable_reply(monkeypatch, reply):
    monkeypatch.setattr(interview_ai, "complete", lambda *_: reply)
    with pytest.raises(AIError):
        interview_ai.ai_evaluate_answer(QUESTION, "answer", False)


def _start(client, headers, answers):
    created = client.post("/api/v1/interviews", headers=headers, json=interview_payload(count=len(answers))).json()
    url = f"/api/v1/interviews/{created['id']}"
    body = [{"questionId": f"q{i + 1}", "text": text, "timedOut": False} for i, text in enumerate(answers)]
    client.patch(url, headers=headers, json={"answers": body})
    return url


def _fake_evaluation(score):
    return {"relevance": score, "accuracy": score, "completeness": score, "clarity": score, "overall": score,
            "strengths": ["Clear"], "missingConcepts": [], "suggestions": ["Add an example"], "strongerExample": "Better."}


def test_submit_uses_the_chat_model_for_every_answer(client, headers, monkeypatch):
    scored = []

    def fake(question, text, timed_out):
        scored.append(question["id"])
        return _fake_evaluation(7)

    monkeypatch.setattr(interviews, "ai_enabled", lambda: True)
    monkeypatch.setattr(interviews, "ai_evaluate_answer", fake)
    url = _start(client, headers, ["First answer.", "", "Third answer."])
    body = client.post(f"{url}/submit", headers=headers).json()
    assert body["evaluator"] == "ai"
    assert sorted(scored) == ["q1", "q3"]  # the empty answer is not sent to the AI
    assert body["answers"][0]["evaluation"]["strengths"] == ["Clear"]
    assert body["answers"][1]["evaluation"]["overall"] == 0
    assert body["overall"] == round((7 + 0 + 7) / 3, 1)


def test_submit_retries_an_answer_once(client, headers, monkeypatch):
    calls = {"q1": 0}

    def flaky(question, text, timed_out):
        if question["id"] == "q1":
            calls["q1"] += 1
            if calls["q1"] == 1:
                raise AIError("not JSON")
        return _fake_evaluation(8)

    monkeypatch.setattr(interviews, "ai_enabled", lambda: True)
    monkeypatch.setattr(interviews, "ai_evaluate_answer", flaky)
    body = client.post(f"{_start(client, headers, ['One.', 'Two.'])}/submit", headers=headers).json()
    assert body["evaluator"] == "ai" and calls["q1"] == 2


def test_submit_uses_the_mock_scorer_if_an_answer_cannot_be_marked(client, headers, monkeypatch):
    def broken_for_q2(question, text, timed_out):
        if question["id"] == "q2":
            raise AIError("down")
        return _fake_evaluation(9)

    monkeypatch.setattr(interviews, "ai_enabled", lambda: True)
    monkeypatch.setattr(interviews, "ai_evaluate_answer", broken_for_q2)
    body = client.post(f"{_start(client, headers, ['One.', 'Two.'])}/submit", headers=headers).json()
    assert body["evaluator"] == "mock"
    assert body["answers"][0]["evaluation"]["strengths"] == ["You made a clear attempt at the question."]


def test_submit_with_no_answers_is_mock(client, headers, monkeypatch):
    monkeypatch.setattr(interviews, "ai_enabled", lambda: True)
    monkeypatch.setattr(interviews, "ai_evaluate_answer", lambda *_: pytest.fail("should not be called"))
    body = client.post(f"{_start(client, headers, ['', ''])}/submit", headers=headers).json()
    assert body["evaluator"] == "mock" and body["overall"] == 0


def test_ai_marks_an_off_topic_answer_irrelevant(monkeypatch):
    reply = '{"relevant": false, "relevance": 3, "accuracy": 4, "completeness": 2, "clarity": 8, "strengths": ["Fluent"], "missingConcepts": ["What a list is"], "suggestions": ["Talk about lists"], "strongerExample": "A list is ..."}'
    monkeypatch.setattr(interview_ai, "complete", lambda *_: reply)
    result = interview_ai.ai_evaluate_answer(QUESTION, "I love painting landscapes at the weekend.", False)
    assert result["irrelevant"] is True
    assert result["overall"] == 0 and result["relevance"] == 0 and result["clarity"] == 0 and result["accuracy"] == 0
    assert result["strengths"] == []
    assert result["suggestions"][0] == interview_ai.IRRELEVANT_TIP
    assert result["missingConcepts"] == ["What a list is"]


def test_ai_keeps_a_weak_but_relevant_answer(monkeypatch):
    monkeypatch.setattr(interview_ai, "complete", lambda *_: '{"relevant": true, "relevance": 3, "accuracy": 2, "completeness": 2, "clarity": 5}')
    result = interview_ai.ai_evaluate_answer(QUESTION, "A list is a thing, I think.", False)
    assert result["irrelevant"] is False and result["overall"] == 3


def test_mock_scorer_flags_a_clearly_off_topic_answer():
    from app.services.evaluation import evaluate_answer

    off_topic = evaluate_answer(QUESTION, "Yesterday I painted beautiful mountain landscapes using bright watercolour paints outdoors.", False)
    assert off_topic["irrelevant"] is True and off_topic["overall"] == 0
    on_topic = evaluate_answer(QUESTION, "A list keeps items in order and you can change it after creating it, unlike a tuple.", False)
    assert on_topic["irrelevant"] is False and on_topic["overall"] > 0
    short = evaluate_answer(QUESTION, "No idea.", False)
    assert short["irrelevant"] is False  # too short to judge


def test_irrelevant_flag_is_stored_with_the_interview(client, headers, monkeypatch):
    def fake(question, text, timed_out):
        return {**_fake_evaluation(0), "irrelevant": question["id"] == "q1"}

    monkeypatch.setattr(interviews, "ai_enabled", lambda: True)
    monkeypatch.setattr(interviews, "ai_evaluate_answer", fake)
    url = _start(client, headers, ["Painting.", "A real answer."])
    client.post(f"{url}/submit", headers=headers)
    stored = client.get(url, headers=headers).json()["answers"]
    assert [a["evaluation"]["irrelevant"] for a in stored] == [True, False]


def test_mock_scorer_never_flags_a_personal_story():
    from app.services.evaluation import evaluate_answer

    story = evaluate_answer({**QUESTION, "category": "behavioral"}, "When our supplier withdrew suddenly, I reorganised everyone, negotiated alternatives and delivered anyway.", False)
    assert story["irrelevant"] is False


def test_feedback_is_written_in_the_learners_language():
    from app.services.interview_ai import _prompt

    question = {"text": "What is Git?", "category": "technical", "modelAnswer": "Version control.", "language": "Tamil"}
    prompt = _prompt(question, "Git tracks changes.", False)
    assert "in Tamil" in prompt and "any language" in prompt
    english = _prompt({**question, "language": "English"}, "Git tracks changes.", False)
    assert "Write every text value" not in english


def test_interview_marking_uses_the_language_from_settings(client, headers, monkeypatch):
    from .conftest import interview_payload

    seen = []

    def scorer(question, text, timed_out):
        seen.append(question.get("language"))
        return {"relevance": 8, "accuracy": 8, "completeness": 8, "clarity": 8, "overall": 8, "strengths": [], "missingConcepts": [], "suggestions": [], "strongerExample": "x", "irrelevant": False}

    monkeypatch.setattr("app.routers.interviews._scorer", lambda: scorer)
    assert client.put("/api/v1/auth/preferences", json={"language": "Hindi"}, headers=headers).status_code == 200
    interview_id = client.post("/api/v1/interviews", json=interview_payload(1), headers=headers).json()["id"]
    client.patch(f"/api/v1/interviews/{interview_id}", json={"answers": [{"questionId": "q1", "text": "An answer", "timedOut": False}]}, headers=headers)
    assert client.post(f"/api/v1/interviews/{interview_id}/submit", headers=headers).status_code == 200
    assert seen == ["Hindi"]
