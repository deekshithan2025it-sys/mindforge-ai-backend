"""Reads uploaded task evidence (PDF, Word and text files) so the AI can mark it.

Returns the document's text and up to a few of the pictures inside it (for example screenshots
pasted into a report, or the pages of a scanned PDF), resized and saved as JPEG data URLs.
"""
from __future__ import annotations

import base64
import io
from pathlib import PurePosixPath
from typing import Any

MAX_TEXT_CHARS = 30000
MAX_PAGES = 60
MAX_IMAGES = 3
MIN_IMAGE_SIDE = 120  # Smaller pictures are icons or logos, not evidence.
IMAGE_MAX_SIDE = 1600
JPEG_QUALITY = 80

TEXT_EXTENSIONS = {
    ".txt", ".md", ".csv", ".json", ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".cpp",
    ".cs", ".go", ".rb", ".php", ".html", ".css", ".sql", ".xml", ".yaml", ".yml", ".ipynb", ".r", ".sh",
}
SUPPORTED = sorted({".pdf", ".docx"} | TEXT_EXTENSIONS)


class DocumentError(Exception):
    """The file could not be read; the message is safe to show to the learner."""


def _decode(data: str) -> bytes:
    # Accept a plain base64 string or a data URL.
    if data.startswith("data:") and "," in data:
        data = data.split(",", 1)[1]
    try:
        return base64.b64decode(data, validate=True)
    except ValueError as exc:
        raise DocumentError("The file could not be read. Please upload it again.") from exc


def _jpeg_data_url(raw: bytes) -> str | None:
    """Resizes a picture and returns it as a JPEG data URL, or None if it is too small or unreadable."""
    from PIL import Image  # Imported here so the app starts even if Pillow is missing.

    try:
        with Image.open(io.BytesIO(raw)) as image:
            if min(image.size) < MIN_IMAGE_SIDE:
                return None
            image = image.convert("RGB")
            image.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE))
            out = io.BytesIO()
            image.save(out, format="JPEG", quality=JPEG_QUALITY)
    except Exception:  # noqa: BLE001 - any unreadable picture is simply skipped
        return None
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def _pictures(raws: list[bytes]) -> list[str]:
    # Largest pictures first: they are the most likely to be screenshots or scanned pages.
    pictures: list[str] = []
    for raw in sorted(raws, key=len, reverse=True):
        url = _jpeg_data_url(raw)
        if url:
            pictures.append(url)
        if len(pictures) >= MAX_IMAGES:
            break
    return pictures


def _read_pdf(raw: bytes) -> tuple[str, list[str], int]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            raise DocumentError("This PDF is password-protected. Please upload a copy without a password.")
        pages = reader.pages[:MAX_PAGES]
        text = "\n\n".join((page.extract_text() or "").strip() for page in pages).strip()
        raws: list[bytes] = []
        for page in pages:
            try:
                raws.extend(image.data for image in page.images)
            except Exception:  # noqa: BLE001 - a page with an unusual picture format still gives its text
                continue
            if len(raws) >= MAX_IMAGES * 4:
                break
        return text, _pictures(raws), len(reader.pages)
    except DocumentError:
        raise
    except (PdfReadError, ValueError, KeyError, OSError) as exc:
        raise DocumentError("This PDF could not be read. It may be damaged; try saving it again.") from exc


def _read_docx(raw: bytes) -> tuple[str, list[str], int]:
    import docx
    from docx.opc.exceptions import PackageNotFoundError

    try:
        document = docx.Document(io.BytesIO(raw))
    except (PackageNotFoundError, ValueError, KeyError, OSError) as exc:
        raise DocumentError("This Word file could not be read. Save it as .docx and upload it again.") from exc
    lines = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))
    raws = [rel.target_part.blob for rel in document.part.rels.values() if "image" in rel.reltype and not rel.is_external]
    return "\n".join(lines).strip(), _pictures(raws), 0


def extract(name: str, data: str) -> dict[str, Any]:
    """Returns {"name", "text", "images", "pages", "truncated"} for an uploaded document."""
    suffix = PurePosixPath(name.lower()).suffix
    if suffix == ".doc":
        raise DocumentError("Old .doc files are not supported. Save the file as .docx or PDF and upload it again.")
    if suffix not in SUPPORTED:
        raise DocumentError(f"{suffix or 'This file type'} files are not supported. Upload a PDF, Word (.docx) or text file.")
    raw = _decode(data)
    if not raw:
        raise DocumentError("The file is empty.")

    if suffix == ".pdf":
        text, images, pages = _read_pdf(raw)
    elif suffix == ".docx":
        text, images, pages = _read_docx(raw)
    else:
        text, images, pages = raw.decode("utf-8", errors="replace").strip(), [], 0

    if not text and not images:
        raise DocumentError("No text or pictures were found in this file.")
    return {
        "name": name,
        "text": text[:MAX_TEXT_CHARS],
        "images": images,
        "pages": pages,
        "truncated": len(text) > MAX_TEXT_CHARS,
    }
