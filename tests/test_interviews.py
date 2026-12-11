from tests.conftest import interview_payload, register


def test_full_interview_flow(client, headers):
    created = client.post("/api/v1/interviews", headers=headers, json=interview_payload(2))
    assert created.status_code == 201
    interview = created.json()
    assert interview["progress"] == {"index": 0, "reviewing": False}
    url = f"/api/v1/interviews/{interview['id']}"

    saved = client.patch(
        url,
        headers=headers,
        json={
            "answers": [{"questionId": "q1", "text": "A list is ordered and mutable.", "timedOut": False}],
            "progress": {"index": 1, "reviewing": False},
        },
    )
    assert saved.status_code == 200
    assert saved.json()["progress"]["index"] == 1

    submitted = client.post(f"{url}/submit", headers=headers)
    assert submitted.status_code == 200
    body = submitted.json()
    assert body["completedAt"] and body["evaluator"] == "mock"
    assert len(body["answers"]) == 2
    assert body["answers"][1]["evaluation"]["overall"] == 0  # unanswered question
    assert body["overall"] is not None


def test_submitted_interview_cannot_change_or_resubmit(client, headers):
    interview_id = client.post("/api/v1/interviews", headers=headers, json=interview_payload()).json()["id"]
    url = f"/api/v1/interviews/{interview_id}"
    client.post(f"{url}/submit", headers=headers)
    assert client.post(f"{url}/submit", headers=headers).status_code == 409
    assert client.patch(url, headers=headers, json={"progress": {"index": 0, "reviewing": True}}).status_code == 409


def test_starting_a_new_interview_abandons_the_unfinished_one(client, headers):
    first = client.post("/api/v1/interviews", headers=headers, json=interview_payload()).json()["id"]
    second = client.post("/api/v1/interviews", headers=headers, json=interview_payload()).json()["id"]
    listed = [i["id"] for i in client.get("/api/v1/interviews", headers=headers).json()]
    assert listed == [second]
    assert client.get(f"/api/v1/interviews/{first}", headers=headers).json()["abandonedAt"]


def test_question_count_must_match_config(client, headers):
    payload = interview_payload(2)
    payload["config"]["count"] = 3
    assert client.post("/api/v1/interviews", headers=headers, json=payload).status_code == 422


def test_answers_must_reference_the_interview(client, headers):
    interview_id = client.post("/api/v1/interviews", headers=headers, json=interview_payload()).json()["id"]
    response = client.patch(
        f"/api/v1/interviews/{interview_id}",
        headers=headers,
        json={"answers": [{"questionId": "not-a-question", "text": "x"}]},
    )
    assert response.status_code == 422


def test_interviews_are_private(client, headers):
    interview_id = client.post("/api/v1/interviews", headers=headers, json=interview_payload()).json()["id"]
    other = register(client, email="someone@example.com", name="Someone Else")
    assert client.get(f"/api/v1/interviews/{interview_id}", headers=other).status_code == 404
    assert client.get("/api/v1/interviews", headers=other).json() == []
