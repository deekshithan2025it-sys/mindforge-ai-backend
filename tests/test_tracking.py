"""Active time, font and language preferences, and journey attempts."""
from tests.conftest import journey_payload, register


def test_activity_adds_seconds_to_the_server_total(client, headers):
    assert client.get("/api/v1/auth/me", headers=headers).json()["activeSeconds"] == 0

    first = client.post("/api/v1/auth/activity", json={"seconds": 30}, headers=headers)
    assert first.status_code == 200, first.text
    assert first.json() == {"activeSeconds": 30}

    second = client.post("/api/v1/auth/activity", json={"seconds": 45}, headers=headers)
    assert second.json() == {"activeSeconds": 75}
    assert client.get("/api/v1/auth/me", headers=headers).json()["activeSeconds"] == 75


def test_activity_rejects_out_of_range_values(client, headers):
    assert client.post("/api/v1/auth/activity", json={"seconds": -1}, headers=headers).status_code == 422
    assert client.post("/api/v1/auth/activity", json={"seconds": 3601}, headers=headers).status_code == 422


def test_activity_requires_login(client):
    assert client.post("/api/v1/auth/activity", json={"seconds": 10}).status_code == 401


def test_preferences_store_language_font_size_and_font_family(client, headers):
    defaults = client.get("/api/v1/auth/preferences", headers=headers).json()
    assert defaults["language"] == "English"
    assert defaults["fontSize"] == 16
    assert defaults["fontFamily"] == "default"

    saved = client.put(
        "/api/v1/auth/preferences",
        json={**defaults, "language": "Tamil", "fontSize": 20, "fontFamily": "serif"},
        headers=headers,
    )
    assert saved.status_code == 200, saved.text

    again = client.get("/api/v1/auth/preferences", headers=headers).json()
    assert again["language"] == "Tamil"
    assert again["fontSize"] == 20
    assert again["fontFamily"] == "serif"


def test_preferences_reject_unknown_font_family_and_size(client, headers):
    defaults = client.get("/api/v1/auth/preferences", headers=headers).json()
    bad_family = client.put("/api/v1/auth/preferences", json={**defaults, "fontFamily": "comic"}, headers=headers)
    bad_size = client.put("/api/v1/auth/preferences", json={**defaults, "fontSize": 40}, headers=headers)
    assert bad_family.status_code == 422
    assert bad_size.status_code == 422


def test_journey_keeps_attempt_and_previous_attempt_id(client, headers):
    first = client.post("/api/v1/journeys", json=journey_payload(), headers=headers).json()
    assert first["attempt"] == 1
    assert first["previousAttemptId"] is None
    assert first["closed"] is False
    assert first["closedAt"] is None

    payload = {**journey_payload(), "attempt": 2, "previousAttemptId": first["id"]}
    second = client.post("/api/v1/journeys", json=payload, headers=headers).json()
    assert second["attempt"] == 2
    assert second["previousAttemptId"] == first["id"]


def test_close_journey_sets_closed_once_and_keeps_the_first_time(client, headers):
    journey = client.post("/api/v1/journeys", json=journey_payload(), headers=headers).json()

    closed = client.post(f"/api/v1/journeys/{journey['id']}/close", headers=headers)
    assert closed.status_code == 200, closed.text
    body = closed.json()
    assert body["closed"] is True
    assert body["closedAt"] is not None

    again = client.post(f"/api/v1/journeys/{journey['id']}/close", headers=headers).json()
    assert again["closed"] is True
    assert again["closedAt"] == body["closedAt"]


def test_close_is_limited_to_the_owner(client, headers):
    journey = client.post("/api/v1/journeys", json=journey_payload(), headers=headers).json()
    other = register(client, email="grace@example.com", name="Grace Hopper")

    response = client.post(f"/api/v1/journeys/{journey['id']}/close", headers=other)
    assert response.status_code == 404
