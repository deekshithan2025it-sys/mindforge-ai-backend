"""Reads uploaded task evidence (documents) so it can be shown and marked by the AI."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from pydantic import Field

from ..deps import CurrentUser
from ..schemas import CamelModel
from ..services.documents import DocumentError, extract

router = APIRouter(prefix="/files", tags=["files"])

# 10 MB files arrive as about 13.4 million base64 characters.
MAX_BASE64_CHARS = 14_000_000


class ExtractIn(CamelModel):
    name: str = Field(min_length=1, max_length=255)
    # The file as base64 (or a data URL).
    data: str = Field(min_length=1, max_length=MAX_BASE64_CHARS)


class ExtractOut(CamelModel):
    name: str
    text: str
    images: list[str]
    pages: int
    truncated: bool


@router.post("/extract", response_model=ExtractOut)
def extract_document(payload: ExtractIn, _: CurrentUser) -> ExtractOut:
    try:
        return ExtractOut(**extract(payload.name, payload.data))
    except DocumentError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
