"""AI translation of interface and lesson text, with a shared cache in the database.

Each English text is translated once per language and stored, so later visitors get it instantly.
"""
from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models import Translation
from .ai import AIError, complete

# The languages offered in Settings. Other values are refused, so the cache cannot be filled with junk.
LANGUAGES = ("Tamil", "Hindi", "Malayalam", "Telugu", "French")

# Small batches come back quickly and in parallel, so a lesson is translated in seconds.
BATCH_ITEMS = 30
BATCH_CHARS = 2500
PARALLEL_BATCHES = 6
# Indian scripts take several times more model tokens than the English they translate.
WIDE_SCRIPTS = ("Tamil", "Hindi", "Malayalam", "Telugu")
MAX_TOKENS = 8000
HAS_LETTERS = re.compile(r"[^\W\d_]", re.UNICODE)

SYSTEM = (
    "You translate the interface and lessons of MindForge AI, an online learning app, for learners. "
    "Translate naturally and clearly, as a native speaker would write for students. Respond with a JSON array of strings only."
)


def _key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _needs_translation(text: str) -> bool:
    # Numbers, symbols and empty strings stay as they are.
    return bool(HAS_LETTERS.search(text))


def _batches(texts: list[str]) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    size = 0
    for text in texts:
        if current and (len(current) >= BATCH_ITEMS or size + len(text) > BATCH_CHARS):
            batches.append(current)
            current, size = [], 0
        current.append(text)
        size += len(text)
    if current:
        batches.append(current)
    return batches


def _ask(language: str, texts: list[str]) -> list[str]:
    prompt = (
        f"Translate each string into {language}. Return a JSON array with exactly {len(texts)} strings, in the same order.\n"
        "Rules:\n"
        "- Keep these unchanged: product names (MindForge AI, MindForge, Nova), numbers, scores such as 7/10, "
        "code, file names, URLs, email addresses, and placeholders such as {name}.\n"
        "- Keep line breaks, Markdown symbols, bullet characters and punctuation at the ends of strings.\n"
        f"- Translate everything else, including headings, short labels and technical terms: write the {language} term, "
        "and for a technical term add the English term in brackets after it (for example the translation of "
        "'Machine learning' followed by '(Machine learning)'). Only names of programming languages, tools and products "
        "(Python, SQL, Git, Excel, API) stay as they are.\n"
        "- Translate each string on its own; do not merge or split strings.\n\n"
        + json.dumps(texts, ensure_ascii=False)
    )
    per_char = 3 if language in WIDE_SCRIPTS else 1
    raw = complete(SYSTEM, [{"role": "user", "content": prompt}], min(MAX_TOKENS, 400 + sum(len(t) for t in texts) * per_char))
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        raise AIError("The translation was not a JSON array.")
    try:
        result = json.loads(match.group(0))
    except ValueError as exc:
        raise AIError("The translation was not valid JSON.") from exc
    if not isinstance(result, list) or len(result) != len(texts) or not all(isinstance(r, str) for r in result):
        raise AIError("The translation did not match the texts sent.")
    return result


def _translate_batch(language: str, texts: list[str]) -> dict[str, str]:
    """Translations for one batch. A failed batch is retried in halves; texts that still fail are left out."""
    try:
        return dict(zip(texts, _ask(language, texts)))
    except AIError:
        if len(texts) == 1:
            return {}
        middle = len(texts) // 2
        return {**_translate_batch(language, texts[:middle]), **_translate_batch(language, texts[middle:])}


def _translated(language: str, source: str, result: str) -> bool:
    """False when the model gave the text back unchanged in a language with its own script (not a translation)."""
    return bool(result.strip()) and not (language in WIDE_SCRIPTS and result.strip() == source.strip() and len(HAS_LETTERS.findall(source)) > 3)


def translate(db: Session, language: str, texts: list[str]) -> list[str]:
    """Returns the texts translated into language, in order. Raises AIUnavailable if the AI is off."""
    return translate_reporting(db, language, texts)[0]


def translate_reporting(db: Session, language: str, texts: list[str]) -> tuple[list[str], list[int]]:
    """The translations, and the positions of texts that could not be translated this time (sent back
    unchanged and not cached, so the caller can ask again later)."""
    # Leading and trailing spaces are kept as they are; only the words are translated.
    parts = [(t[: len(t) - len(t.lstrip())], t.strip(), t[len(t.rstrip()):]) for t in texts]
    wanted = sorted({core for _, core, _ in parts if core and _needs_translation(core)})

    found: dict[str, str] = {}
    if wanted:
        keys = {_key(t): t for t in wanted}
        rows = db.execute(
            select(Translation.source_hash, Translation.translated).where(
                Translation.language == language, Translation.source_hash.in_(list(keys))
            )
        )
        # Older entries where the model gave the English back are not real translations: translate them again.
        found = {keys[h]: translated for h, translated in rows if _translated(language, keys[h], translated)}

    missing = [t for t in wanted if t not in found]
    if missing:
        batches = _batches(missing)
        # AIUnavailable (no AI set up) is not caught, so the caller can answer 503.
        with ThreadPoolExecutor(max_workers=min(PARALLEL_BATCHES, len(batches))) as pool:
            for result in pool.map(lambda b: _translate_batch(language, b), batches):
                found.update({source: text for source, text in result.items() if _translated(language, source, text)})
        new = [t for t in missing if t in found]
        if new:
            # merge, not add: an older entry that held the English text is replaced.
            for t in new:
                db.merge(Translation(language=language, source_hash=_key(t), source=t, translated=found[t]))
            try:
                db.commit()
            except IntegrityError:
                # Another request stored some of the same texts at the same moment; theirs are kept.
                db.rollback()

    wanted_set = set(wanted)
    failed = [i for i, (_, core, _) in enumerate(parts) if core in wanted_set and core not in found]
    return [lead + found.get(core, core) + trail for lead, core, trail in parts], failed
