"""Course content: served from the database, and the seed files are complete."""
import json
from pathlib import Path

from app.database import SessionLocal
from app.models import ContentItem

DATA = Path(__file__).resolve().parents[1] / "app" / "data"

# Every template key the app fills in. If one is missing, lesson generation would show a blank.
REQUIRED_TEMPLATES = {
    "lesson.context", "lesson.overview", "lesson.section.what.heading", "lesson.section.what.body",
    "lesson.section.why.heading", "lesson.section.why.body", "lesson.section.think.heading", "lesson.section.think.body",
    "lesson.keypoint.1", "lesson.keypoint.2", "lesson.keypoint.3", "lesson.example", "lesson.takeaway.1", "lesson.takeaway.2",
    "step.objective", "step.activity", "step.instructions", "step.expectedOutput",
    "mcq.distractor.1", "mcq.distractor.2", "mcq.distractor.3", "mcq.question.keyPoint", "mcq.question.takeaway",
    "mcq.question.focus", "mcq.question.activity", "mcq.question.practice", "mcq.explanation",
    "task.code", "task.screenshot.1", "task.screenshot.2", "task.screenshot.3", "task.text.1", "task.text.2", "task.text.3",
    "final.code.1", "final.code.2", "final.code.3", "final.screenshot.1", "final.screenshot.2", "final.screenshot.3",
    "final.text.1", "final.text.2", "final.text.3",
    "summary.concepts", "summary.skills", "summary.mcqScore", "summary.mcqSkipped", "summary.mcqNone",
    "summary.tasksScore", "summary.tasksNone", "summary.assessments", "summary.takeaway",
}


def _add(kind, key, position, body):
    with SessionLocal() as db:
        db.add(ContentItem(kind=kind, key=key, position=position, body=body))
        db.commit()


def test_content_needs_sign_in(client):
    assert client.get("/api/v1/content").status_code == 401


def test_content_is_grouped_from_the_database(client, headers):
    _add("ai_step", "ai-1", 0, {"name": "Foundations", "focus": "f", "practice": "p", "objective": "o", "activity": "a", "lesson": {}})
    _add("diagram", "rules", 0, {"kind": "flow", "title": "Rules", "steps": ["one", "two"]})
    _add("py_problem", "py-1", 0, {"text": "Write a function."})
    _add("template", "lesson.context", 0, {"value": " In this journey the focus is {description}."})

    response = client.get("/api/v1/content", headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["aiSteps"][0]["name"] == "Foundations"
    assert body["diagrams"]["rules"]["title"] == "Rules"
    assert body["pyProblems"] == ["Write a function."]
    assert body["templates"]["lesson.context"] == " In this journey the focus is {description}."
    assert body["outlines"] == [] and body["genericOutline"] == []


def test_classifier_file_is_complete():
    data = json.loads((DATA / "classifier.json").read_text(encoding="utf-8"))
    assert len(data["skills"]) == 18
    assert len(data["objectWords"]) == 14
    assert set(data["subjectTracks"]) == {"artificial intelligence", "ai", "machine learning", "marketing", "data science"}
    assert {"classify.skill.note", "classify.subject.note", "classify.object.note", "classify.fallback.note"} <= set(data["messages"])


def test_seed_files_are_complete():
    content = json.loads((DATA / "content.json").read_text(encoding="utf-8"))
    templates = json.loads((DATA / "templates.json").read_text(encoding="utf-8"))

    assert len(content["aiSteps"]) == 10
    assert len(content["outlines"]) == 4
    assert len(content["genericOutline"]) == 10
    assert len(content["diagrams"]) == 12
    assert len(content["pyProblems"]) == 10
    assert all(step["name"] and step["lesson"]["sections"] for step in content["aiSteps"])
    assert all(o["match"] and isinstance(o["steps"], list) for o in content["outlines"])

    missing = REQUIRED_TEMPLATES - set(templates)
    assert not missing, f"templates missing: {sorted(missing)}"
