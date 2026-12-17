"""Certificate eligibility and the overall grade."""
import pytest

from app.services.certificates import BELOW_THRESHOLD, grade_for
from tests.conftest import journey_payload


@pytest.mark.parametrize(
    ("earned", "maximum", "grade"),
    [
        (98, 100, "O"),
        (92, 100, "A+"),
        (87, 100, "A"),
        (75, 100, "B"),
        (65, 100, "C"),
        (55, 100, "D"),
        (174, 200, "A"),  # 87%
        # Boundaries: the percentage is never rounded up into a higher grade.
        (95, 100, "O"),
        (9499, 10000, "A+"),
        (90, 100, "A+"),
        (8999, 10000, "A"),
        (80, 100, "A"),
        (7999, 10000, "B"),
        (70, 100, "B"),
        (60, 100, "C"),
        (5999, 10000, "D"),
        (50, 100, "D"),  # exactly 50% qualifies
        (4999, 10000, BELOW_THRESHOLD),
        (45, 100, BELOW_THRESHOLD),
        (0, 0, BELOW_THRESHOLD),
    ],
)
def test_grade_scale(earned, maximum, grade):
    assert grade_for(earned, maximum) == grade


def _journey(client, headers, certified=True):
    payload = journey_payload()  # two lessons: maximum = 2 x 15 + 50 = 80
    payload["certified"] = certified
    return client.post("/api/v1/journeys", headers=headers, json=payload).json()["id"]


def _finish_lessons(client, headers, journey_id, mcq=5, task=10, lessons=(1, 2)):
    for n in lessons:
        url = f"/api/v1/journeys/{journey_id}/steps/{n}"
        client.patch(url, headers=headers, json={"mcqScore": mcq, "taskScore": task, "status": "completed"})


def _final(client, headers, journey_id, mcq=None, task=None):
    if mcq is not None:
        client.post(f"/api/v1/journeys/{journey_id}/final-mcq", headers=headers, json={"score": mcq})
    if task is not None:
        client.post(f"/api/v1/journeys/{journey_id}/final-task", headers=headers, json={"score": task})
    return client.get(f"/api/v1/journeys/{journey_id}", headers=headers).json()["certificate"]


def test_qualifying_learner_gets_the_grade(client, headers):
    journey_id = _journey(client, headers)
    _finish_lessons(client, headers, journey_id)  # 30 of 30
    cert = _final(client, headers, journey_id, mcq=18, task=26)  # 44 of 50
    assert cert["earned"] == 74 and cert["maximum"] == 80  # 92.5%
    assert cert["completed"] is True and cert["eligible"] is True
    assert cert["grade"] == "A+"


def test_grade_is_in_the_journey_list_too(client, headers):
    journey_id = _journey(client, headers)
    _finish_lessons(client, headers, journey_id)
    _final(client, headers, journey_id, mcq=20, task=30)
    listed = client.get("/api/v1/journeys", headers=headers).json()
    assert next(j for j in listed if j["id"] == journey_id)["certificate"]["grade"] == "O"


def test_incomplete_lesson_gets_no_certificate(client, headers):
    journey_id = _journey(client, headers)
    _finish_lessons(client, headers, journey_id, lessons=(1,))
    cert = _final(client, headers, journey_id, mcq=20, task=30)
    assert cert["completed"] is False and cert["eligible"] is False and cert["grade"] is None


def test_missing_final_assessment_score_gets_no_certificate(client, headers):
    journey_id = _journey(client, headers)
    _finish_lessons(client, headers, journey_id)
    cert = _final(client, headers, journey_id, mcq=20)  # final tasks never submitted
    assert cert["completed"] is False and cert["eligible"] is False and cert["grade"] is None
    # The missing part still counts towards the maximum, so nothing is inflated.
    assert cert["earned"] == 50 and cert["maximum"] == 80


def test_below_threshold_gets_no_certificate(client, headers):
    journey_id = _journey(client, headers)
    _finish_lessons(client, headers, journey_id, mcq=2, task=4)  # 12 of 30
    cert = _final(client, headers, journey_id, mcq=10, task=15)  # 25 of 50 -> 37 of 80 = 46%
    assert cert["completed"] is True and cert["eligible"] is False and cert["grade"] is None


def test_knowledge_track_gets_no_certificate(client, headers):
    journey_id = _journey(client, headers, certified=False)
    _finish_lessons(client, headers, journey_id)
    cert = _final(client, headers, journey_id, mcq=20, task=30)
    assert cert["completed"] is True and cert["eligible"] is False and cert["grade"] is None


@pytest.mark.parametrize("language", ["English", "Tamil", "Hindi", "Malayalam", "Telugu"])
def test_course_language_is_stored_with_the_journey(client, headers, language):
    payload = journey_payload()
    payload["language"] = language
    created = client.post("/api/v1/journeys", headers=headers, json=payload).json()
    assert created["language"] == language
    assert client.get(f"/api/v1/journeys/{created['id']}", headers=headers).json()["language"] == language


def test_course_language_is_independent_of_the_interface_language(client, headers):
    prefs = client.get("/api/v1/auth/preferences", headers=headers).json()
    client.put("/api/v1/auth/preferences", headers=headers, json={**prefs, "language": "Hindi"})
    payload = journey_payload()
    payload["language"] = "Tamil"
    journey_id = client.post("/api/v1/journeys", headers=headers, json=payload).json()["id"]
    # Changing the interface language later does not change the course's language.
    client.put("/api/v1/auth/preferences", headers=headers, json={**prefs, "language": "English"})
    assert client.get(f"/api/v1/journeys/{journey_id}", headers=headers).json()["language"] == "Tamil"


def test_journey_without_a_language_stays_unknown(client, headers):
    created = client.post("/api/v1/journeys", headers=headers, json=journey_payload()).json()
    assert created["language"] is None


def test_unsupported_language_is_rejected(client, headers):
    payload = journey_payload()
    payload["language"] = "Klingon"
    assert client.post("/api/v1/journeys", headers=headers, json=payload).status_code == 422


@pytest.mark.parametrize("language", ["Kannada", "Bengali", "Marathi", "Gujarati", "French"])
def test_only_the_app_languages_are_offered_for_courses(client, headers, language):
    payload = journey_payload()
    payload["language"] = language
    assert client.post("/api/v1/journeys", headers=headers, json=payload).status_code == 422
