from tests.conftest import PASSWORD, register


def test_register_then_read_profile(client):
    headers = register(client, email="grace@example.com", name="Grace Hopper")
    response = client.get("/api/v1/auth/me", headers=headers)
    assert response.status_code == 200
    body = response.json()
    assert body["email"] == "grace@example.com"
    assert body["name"] == "Grace Hopper"
    assert "password" not in body and "passwordHash" not in body


def test_duplicate_email_is_rejected(client):
    register(client, email="dup@example.com")
    response = client.post(
        "/api/v1/auth/register", json={"email": "DUP@example.com", "password": PASSWORD, "name": "Again"}
    )
    assert response.status_code == 409


def test_login_and_wrong_password(client):
    register(client, email="login@example.com")
    ok = client.post("/api/v1/auth/login", json={"email": "login@example.com", "password": PASSWORD})
    assert ok.status_code == 200 and ok.json()["accessToken"]
    bad = client.post("/api/v1/auth/login", json={"email": "login@example.com", "password": "wrong-password"})
    assert bad.status_code == 401


def test_protected_routes_need_a_token(client):
    assert client.get("/api/v1/journeys").status_code == 401
    assert client.get("/api/v1/journeys", headers={"Authorization": "Bearer not-a-token"}).status_code == 401


def test_preferences_default_then_save(client, headers):
    defaults = client.get("/api/v1/auth/preferences", headers=headers).json()
    assert defaults["theme"] == "light" and defaults["interviewVoice"] is True
    saved = {**defaults, "theme": "light", "largeText": True}
    assert client.put("/api/v1/auth/preferences", headers=headers, json=saved).status_code == 200
    assert client.get("/api/v1/auth/preferences", headers=headers).json()["theme"] == "light"


def test_profile_update_changes_only_sent_fields(client, headers):
    response = client.patch("/api/v1/auth/me", headers=headers, json={"country": " Singapore "})
    assert response.status_code == 200
    assert response.json()["country"] == "Singapore"
    assert response.json()["name"] == "Ada Lovelace"


def test_change_password_then_delete_account(client):
    headers = register(client, email="pw@example.com")
    wrong = client.put("/api/v1/auth/password", headers=headers, json={"currentPassword": "not-it-123", "newPassword": "newsecret1"})
    assert wrong.status_code == 400
    changed = client.put("/api/v1/auth/password", headers=headers, json={"currentPassword": PASSWORD, "newPassword": "newsecret1"})
    assert changed.status_code == 204
    assert client.post("/api/v1/auth/login", json={"email": "pw@example.com", "password": "newsecret1"}).status_code == 200
    assert client.delete("/api/v1/auth/me", headers=headers).status_code == 204
    assert client.get("/api/v1/auth/me", headers=headers).status_code == 401
