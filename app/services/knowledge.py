"""The knowledge base for retrieval-augmented answers (RAG).

Sources, each split into passages of a readable size:
  journey   -- the learner's own journeys: every lesson's sections, key points, example, takeaways,
               common questions, tasks and MCQ explanations
  course    -- the built-in AI course in the content library
  interview -- the interview question bank, with model answers
  help      -- how MindForge AI works (app/data/help.md)

retrieve() ranks passages by meaning, using embeddings when the embedding model is available
(a question in any supported language finds English passages), and by shared words otherwise.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ..models import BankQuestion, ContentItem, Journey
from .ai import AIError, AIUnavailable
from .embeddings import embed_passages, embed_query, embeddings_enabled, similarity

log = logging.getLogger(__name__)

SCOPES = ("journey", "course", "interview", "help")
MAX_PASSAGE_CHARS = 1400
HELP_FILE = Path(__file__).resolve().parent.parent / "data" / "help.md"
# Passages from the lesson the learner is on rank a little higher than equally good ones elsewhere.
STEP_BOOST = 0.06
JOURNEY_BOOST = 0.02
# Passages much weaker than the best match are left out, and so are passages that barely match at all.
RELATIVE_FLOOR = 0.7
MIN_SIMILARITY = 0.2


@dataclass
class Passage:
    id: str
    kind: str
    title: str
    text: str
    journey_id: str | None = None
    step: int | None = None
    score: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def out(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "text": self.text,
            "journeyId": self.journey_id,
            "step": self.step,
            "score": round(self.score, 3),
        }


def _clean(value: Any) -> str:
    return re.sub(r"[ \t]+", " ", str(value or "")).strip()


def _split(text: str) -> list[str]:
    """Splits long text at paragraph, then sentence boundaries, into passages of a readable size."""
    text = text.strip()
    if len(text) <= MAX_PASSAGE_CHARS:
        return [text] if text else []
    parts: list[str] = []
    current = ""
    for piece in re.split(r"(?<=\n)\s*\n|(?<=[.!?])\s+", text):
        piece = piece.strip()
        if not piece:
            continue
        while len(piece) > MAX_PASSAGE_CHARS:
            parts.append(piece[:MAX_PASSAGE_CHARS])
            piece = piece[MAX_PASSAGE_CHARS:]
        if current and len(current) + len(piece) + 1 > MAX_PASSAGE_CHARS:
            parts.append(current)
            current = piece
        else:
            current = f"{current} {piece}".strip() if current else piece
    if current:
        parts.append(current)
    return parts


def _add(out: list[Passage], base_id: str, kind: str, title: str, text: str, **kw: Any) -> None:
    for i, part in enumerate(_split(text)):
        out.append(Passage(id=f"{base_id}" + (f"#{i + 1}" if i else ""), kind=kind, title=title, text=part, **kw))


def lesson_passages(lesson: dict[str, Any], base: str, label: str, kind: str, **kw: Any) -> list[Passage]:
    """Passages from one lesson document (the shape the frontend stores)."""
    out: list[Passage] = []
    if not isinstance(lesson, dict):
        return out
    if lesson.get("overview"):
        _add(out, f"{base}:overview", kind, f"{label}: overview", _clean(lesson["overview"]), **kw)
    for i, section in enumerate(lesson.get("sections") or []):
        if isinstance(section, dict) and section.get("body"):
            heading = _clean(section.get("heading")) or f"Section {i + 1}"
            _add(out, f"{base}:section{i + 1}", kind, f"{label}: {heading}", f"{heading}\n{_clean(section['body'])}", **kw)
    points = [*(lesson.get("keyPoints") or []), *(lesson.get("takeaways") or [])]
    if points:
        _add(out, f"{base}:points", kind, f"{label}: key points", "\n".join(f"- {_clean(p)}" for p in points), **kw)
    if lesson.get("example"):
        _add(out, f"{base}:example", kind, f"{label}: worked example", _clean(lesson["example"]), **kw)
    for i, faq in enumerate(lesson.get("faqs") or []):
        if isinstance(faq, dict) and faq.get("a"):
            _add(out, f"{base}:faq{i + 1}", kind, f"{label}: {_clean(faq.get('q'))}", f"Q: {_clean(faq.get('q'))}\nA: {_clean(faq['a'])}", **kw)
    return out


def journey_passages(journey: Journey) -> list[Passage]:
    out: list[Passage] = []
    for step in journey.steps:
        label = f"{journey.topic}, lesson {step.number}: {step.title}"
        kw = {"journey_id": journey.id, "step": step.number}
        base = f"journey:{journey.id}:{step.number}"
        if step.objective:
            _add(out, f"{base}:objective", "journey", f"{label}: objective", _clean(step.objective), **kw)
        out.extend(lesson_passages(step.lesson or {}, base, label, "journey", **kw))
        tasks = [t for t in (step.tasks or []) if isinstance(t, dict) and t.get("title")]
        if tasks:
            lines = [f"Task {i + 1}: {_clean(t['title'])}\nCriteria: " + "; ".join(_clean(c) for c in t.get("criteria") or []) for i, t in enumerate(tasks)]
            _add(out, f"{base}:tasks", "journey", f"{label}: practical tasks", "\n".join(lines), **kw)
        mcqs = [m for m in (step.mcq or []) if isinstance(m, dict) and m.get("question")]
        if mcqs:
            lines = []
            for m in mcqs:
                options = m.get("options") or []
                answer = m.get("answer")
                correct = options[answer] if isinstance(answer, int) and 0 <= answer < len(options) else ""
                lines.append(f"Q: {_clean(m['question'])}\nCorrect answer: {_clean(correct)}\nWhy: {_clean(m.get('explanation'))}")
            _add(out, f"{base}:mcq", "journey", f"{label}: MCQ explanations", "\n\n".join(lines), **kw)
    return out


def course_passages(db: Session) -> list[Passage]:
    out: list[Passage] = []
    rows = db.scalars(select(ContentItem).where(ContentItem.kind == "ai_step").order_by(ContentItem.position)).all()
    for n, row in enumerate(rows, start=1):
        body = row.body if isinstance(row.body, dict) else {}
        label = f"Course library, Artificial Intelligence lesson {n}: {_clean(body.get('name'))}"
        if body.get("objective"):
            _add(out, f"course:{row.key}:objective", "course", f"{label}: objective", _clean(body["objective"]))
        out.extend(lesson_passages(body.get("lesson") or {}, f"course:{row.key}", label, "course"))
    return out


def interview_passages(db: Session) -> list[Passage]:
    out: list[Passage] = []
    for q in db.scalars(select(BankQuestion).order_by(BankQuestion.id)).all():
        label = f"Interview question bank ({q.category}{', ' + q.role if q.role else ''}, {q.difficulty})"
        _add(out, f"interview:{q.id}", "interview", f"{label}: {_clean(q.text)[:120]}", f"Question: {_clean(q.text)}\nModel answer: {_clean(q.model_answer)}")
    return out


def help_passages() -> list[Passage]:
    out: list[Passage] = []
    try:
        text = HELP_FILE.read_text(encoding="utf-8")
    except OSError:
        return out
    for i, block in enumerate(re.split(r"^## ", text, flags=re.MULTILINE)):
        if not block.strip():
            continue
        heading, _, body = block.partition("\n")
        _add(out, f"help:{i}", "help", f"MindForge AI guide: {heading.strip()}", f"{heading.strip()}\n{body.strip()}")
    return out


def gather(db: Session, user_id: str, scopes: Iterable[str], journey_id: str | None = None) -> list[Passage]:
    scopes = set(scopes)
    passages: list[Passage] = []
    if "journey" in scopes:
        query = select(Journey).where(Journey.owner_id == user_id).options(selectinload(Journey.steps))
        if journey_id:
            query = query.where(Journey.id == journey_id)
        for journey in db.scalars(query).all():
            passages.extend(journey_passages(journey))
    if "course" in scopes:
        passages.extend(course_passages(db))
    if "interview" in scopes:
        passages.extend(interview_passages(db))
    if "help" in scopes:
        passages.extend(help_passages())
    return passages


WORD = re.compile(r"\w+", re.UNICODE)
STOP = set("a an the of to in on for and or is are was were be been it this that what why how when which who do does did i you we they my your with as at by from can should would could not no".split())


def _words(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 1]


def _keyword_scores(query: str, passages: list[Passage]) -> list[float]:
    """BM25-style word matching, used when embeddings are not available."""
    q = set(_words(query))
    if not q or not passages:
        return [0.0] * len(passages)
    docs = [_words(p.title + " " + p.text) for p in passages]
    n = len(docs)
    avg = sum(len(d) for d in docs) / n or 1.0
    df = {w: sum(1 for d in docs if w in d) for w in q}
    scores = []
    for d in docs:
        counts: dict[str, int] = {}
        for w in d:
            if w in q:
                counts[w] = counts.get(w, 0) + 1
        s = 0.0
        for w, tf in counts.items():
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(d) / avg))
        scores.append(s)
    top = max(scores) or 1.0
    # Scaled to the same rough range as embedding similarity.
    return [0.6 * s / top for s in scores]


def retrieve(
    db: Session,
    user_id: str,
    query: str,
    scopes: Iterable[str],
    journey_id: str | None = None,
    step: int | None = None,
    limit: int = 6,
) -> tuple[list[Passage], str]:
    """The passages that best answer the query, best first, and the method used ("embeddings" or "keywords")."""
    passages = gather(db, user_id, scopes, journey_id)
    if not passages or not query.strip():
        return [], "none"
    method = "keywords"
    scores: list[float] | None = None
    if embeddings_enabled():
        try:
            q = embed_query(query)
            vectors = embed_passages(db, [f"{p.title}\n{p.text}" for p in passages])
            scores = [similarity(q, v) for v in vectors]
            method = "embeddings"
        except (AIError, AIUnavailable) as exc:
            log.warning("Embedding retrieval failed, using keywords: %s", exc)
    if scores is None:
        scores = _keyword_scores(query, passages)

    for p, s in zip(passages, scores):
        boost = 0.0
        if journey_id and p.journey_id == journey_id:
            boost += JOURNEY_BOOST
            if step is not None and p.step == step:
                boost += STEP_BOOST
        p.score = s + boost
    ranked = sorted(passages, key=lambda p: p.score, reverse=True)
    best = ranked[0].score
    floor = max(MIN_SIMILARITY, best * RELATIVE_FLOOR)
    return [p for p in ranked[:limit] if p.score >= floor], method
