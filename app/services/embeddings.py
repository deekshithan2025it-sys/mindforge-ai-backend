"""Embeddings for retrieval (RAG), from NVIDIA's multilingual embedding model.

Passage vectors are stored in the database (table "embeddings") and kept in memory, keyed by the
SHA-256 of the passage text, so each passage is embedded once. Vectors are normalised to length 1,
so the similarity of two texts is simply the dot product of their vectors.
"""
from __future__ import annotations

import hashlib
import math
from array import array
from collections import OrderedDict
from collections.abc import Sequence

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Embedding
from .ai import AIError, AIUnavailable

NVIDIA_EMBED_URL = "https://integrate.api.nvidia.com/v1/embeddings"
TIMEOUT_SECONDS = 30.0
BATCH = 48
# The model reads up to a few thousand words; passages are cut well below that.
MAX_TEXT_CHARS = 6000
MEMORY_LIMIT = 6000

_memory: OrderedDict[tuple[str, str], list[float]] = OrderedDict()


def embeddings_enabled() -> bool:
    return bool(get_settings().nvidia_api_key)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalise(vector: Sequence[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]


def _pack(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def _unpack(data: bytes) -> list[float]:
    values = array("f")
    values.frombytes(data)
    return values.tolist()


def _remember(key: tuple[str, str], vector: list[float]) -> None:
    _memory[key] = vector
    _memory.move_to_end(key)
    while len(_memory) > MEMORY_LIMIT:
        _memory.popitem(last=False)


def _call(texts: list[str], kind: str) -> list[list[float]]:
    settings = get_settings()
    if not settings.nvidia_api_key:
        raise AIUnavailable("Retrieval is not configured on the server.")
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH):
        batch = [t[:MAX_TEXT_CHARS] or " " for t in texts[start : start + BATCH]]
        body = {
            "model": settings.nvidia_embed_model,
            "input": batch,
            "input_type": kind,
            "encoding_format": "float",
            "truncate": "END",
            "dimensions": settings.embed_dimensions,
        }
        try:
            response = httpx.post(
                NVIDIA_EMBED_URL,
                headers={"Authorization": f"Bearer {settings.nvidia_api_key}", "Accept": "application/json"},
                json=body,
                timeout=TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as exc:
            raise AIError("The embedding service could not be reached.") from exc
        if response.status_code != 200:
            raise AIError(f"The embedding service returned status {response.status_code}.")
        try:
            data = sorted(response.json()["data"], key=lambda item: item.get("index", 0))
            got = [_normalise([float(x) for x in item["embedding"]]) for item in data]
        except (ValueError, KeyError, TypeError) as exc:
            raise AIError("The embedding service returned an unreadable response.") from exc
        if len(got) != len(batch):
            raise AIError("The embedding service returned the wrong number of vectors.")
        vectors.extend(got)
    return vectors


def embed_query(text: str) -> list[float]:
    """The vector of a question (queries are embedded differently from passages)."""
    model = get_settings().nvidia_embed_model
    key = (model + ":query", text_hash(text))
    if key in _memory:
        _memory.move_to_end(key)
        return _memory[key]
    vector = _call([text], "query")[0]
    _remember(key, vector)
    return vector


def embed_passages(db: Session, texts: list[str]) -> list[list[float]]:
    """The vectors of passages, from memory, then the database, embedding only the new ones."""
    model = get_settings().nvidia_embed_model
    hashes = [text_hash(t) for t in texts]
    found: dict[str, list[float]] = {}
    for h in hashes:
        if (model, h) in _memory:
            found[h] = _memory[(model, h)]

    missing = sorted({h for h in hashes if h not in found})
    for start in range(0, len(missing), 500):
        part = missing[start : start + 500]
        rows = db.execute(select(Embedding.text_hash, Embedding.vector).where(Embedding.model == model, Embedding.text_hash.in_(part)))
        for h, data in rows:
            found[h] = _unpack(data)
            _remember((model, h), found[h])

    new_texts: dict[str, str] = {}
    for h, t in zip(hashes, texts):
        if h not in found:
            new_texts[h] = t
    if new_texts:
        vectors = _call(list(new_texts.values()), "passage")
        for h, vector in zip(new_texts, vectors):
            found[h] = vector
            _remember((model, h), vector)
            db.add(Embedding(model=model, text_hash=h, vector=_pack(vector)))
        try:
            db.commit()
        except IntegrityError:
            # Another request stored the same passages at the same moment; theirs are identical.
            db.rollback()
    return [found[h] for h in hashes]


def similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
