def test_reminder_lifecycle(client, headers):
    created = client.post(
        "/api/v1/reminders", headers=headers, json={"title": "Revise loops", "at": "2026-12-20T09:00:00+08:00"}
    )
    assert created.status_code == 201
    reminder_id = created.json()["id"]
    assert [r["title"] for r in client.get("/api/v1/reminders", headers=headers).json()] == ["Revise loops"]
    assert client.delete(f"/api/v1/reminders/{reminder_id}", headers=headers).status_code == 204
    assert client.get("/api/v1/reminders", headers=headers).json() == []
