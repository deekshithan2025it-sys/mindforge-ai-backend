from tests.conftest import journey_payload, register


def test_create_and_fetch_journey(client, headers):
    created = client.post("/api/v1/journeys", headers=headers, json=journey_payload())
    assert created.status_code == 201
    journey = created.json()
    assert journey["topic"] == "Python basics"
    assert [step["number"] for step in journey["steps"]] == [1, 2]
    assert journey["steps"][0]["status"] == "pending"
    fetched = client.get(f"/api/v1/journeys/{journey['id']}", headers=headers)
    assert fetched.status_code == 200


def test_step_numbers_must_be_unique(client, headers):
    payload = journey_payload()
    payload["steps"][1]["number"] = 1
    assert client.post("/api/v1/journeys", headers=headers, json=payload).status_code == 422


def test_mcq_answer_must_point_to_an_option(client, headers):
    payload = journey_payload()
    payload["steps"][0]["mcq"][0]["answer"] = 5
    assert client.post("/api/v1/journeys", headers=headers, json=payload).status_code == 422


def test_step_progress_and_attempts(client, headers):
    journey_id = client.post("/api/v1/journeys", headers=headers, json=journey_payload()).json()["id"]
    url = f"/api/v1/journeys/{journey_id}/steps/1"
    done = client.patch(url, headers=headers, json={"status": "completed", "bookmarked": True})
    assert done.status_code == 200
    assert done.json()["status"] == "completed" and done.json()["completedAt"]
    scored = client.patch(url, headers=headers, json={"mcqScore": 4})
    assert scored.json()["mcqScore"] == 4 and scored.json()["mcqAttempts"] == 1
    reopened = client.patch(url, headers=headers, json={"status": "in_progress"})
    assert reopened.json()["completedAt"] is None


def test_chat_keeps_the_teacher_notes(client, headers):
    journey_id = client.post("/api/v1/journeys", headers=headers, json=journey_payload()).json()["id"]
    url = f"/api/v1/journeys/{journey_id}/steps/1"
    chat = [
        {"role": "user", "text": "What is a list?"},
        {"role": "ai", "text": "A list is an ordered collection.", "memory": "Confused about ordering; liked the shopping-list analogy."},
    ]
    assert client.patch(url, headers=headers, json={"chat": chat}).status_code == 200
    stored = client.get(f"/api/v1/journeys/{journey_id}", headers=headers).json()["steps"][0]["chat"]
    assert stored == chat


def test_score_out_of_range_is_rejected(client, headers):
    journey_id = client.post("/api/v1/journeys", headers=headers, json=journey_payload()).json()["id"]
    response = client.patch(f"/api/v1/journeys/{journey_id}/steps/1", headers=headers, json={"mcqScore": 9})
    assert response.status_code == 422


def test_final_assessment_results(client, headers):
    journey_id = client.post("/api/v1/journeys", headers=headers, json=journey_payload()).json()["id"]
    mcq = client.post(f"/api/v1/journeys/{journey_id}/final-mcq", headers=headers, json={"score": 18})
    assert mcq.json()["finalScore"] == 18 and mcq.json()["finalMcqAttempts"] == 1
    task = client.post(
        f"/api/v1/journeys/{journey_id}/final-task",
        headers=headers,
        json={"score": 25, "notes": ["Good structure"], "feedback": ["Add tests"]},
    )
    assert task.json()["finalTaskScore"] == 25 and task.json()["finalTaskNotes"] == ["Good structure"]


def test_other_users_cannot_see_or_change_a_journey(client, headers):
    journey_id = client.post("/api/v1/journeys", headers=headers, json=journey_payload()).json()["id"]
    other = register(client, email="other@example.com", name="Other Person")
    assert client.get(f"/api/v1/journeys/{journey_id}", headers=other).status_code == 404
    url = f"/api/v1/journeys/{journey_id}/steps/1"
    assert client.patch(url, headers=other, json={"bookmarked": True}).status_code == 404
    assert client.get("/api/v1/journeys", headers=other).json() == []


def test_delete_journey(client, headers):
    journey_id = client.post("/api/v1/journeys", headers=headers, json=journey_payload()).json()["id"]
    assert client.delete(f"/api/v1/journeys/{journey_id}", headers=headers).status_code == 204
    assert client.get(f"/api/v1/journeys/{journey_id}", headers=headers).status_code == 404


def test_a_long_lesson_chat_is_saved(client, headers):
    journey_id = client.post("/api/v1/journeys", headers=headers, json=journey_payload()).json()["id"]
    chat = [{"role": "user" if i % 2 == 0 else "ai", "text": f"message {i}"} for i in range(300)]
    chat[-1]["text"] = "A long answer with code. " * 700  # about 17500 characters
    response = client.patch(f"/api/v1/journeys/{journey_id}/steps/1", headers=headers, json={"chat": chat})
    assert response.status_code == 200, response.text
    assert len(response.json()["chat"]) == 300


def test_answers_in_another_script_are_never_judged_irrelevant_by_the_mock_scorer():
    from app.services.evaluation import looks_irrelevant

    question = {"category": "technical", "text": "What is version control?", "modelAnswer": "It records changes to files."}
    tamil = "பதிப்பு கட்டுப்பாடு என்பது கோப்புகளில் செய்யப்படும் ஒவ்வொரு மாற்றத்தையும் பதிவு செய்து குழுக்கள் இணைந்து வேலை செய்ய உதவுகிறது"
    assert looks_irrelevant(question, tamil) is False
    english_off_topic = "Bananas grow in warm tropical climates and ripen quickly after harvesting during summer months"
    assert looks_irrelevant(question, english_off_topic) is True
