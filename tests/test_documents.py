"""Reading uploaded task evidence: PDF, Word and text files."""
import base64
import io

from PIL import Image

from app.services import documents


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def picture(width=400, height=300, colour=(30, 120, 200)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(out, format="PNG")
    return out.getvalue()


def text_pdf(text: str) -> bytes:
    """A minimal one-page PDF with a line of text."""
    stream = f"BT /F1 18 Tf 50 700 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return out.getvalue()


def image_pdf() -> bytes:
    """A 'scanned' PDF: one page that is only a picture."""
    out = io.BytesIO()
    Image.new("RGB", (800, 1000), (240, 240, 240)).save(out, format="PDF")
    return out.getvalue()


def test_reads_the_text_of_a_pdf():
    result = documents.extract("report.pdf", b64(text_pdf("Accuracy was 92 percent")))
    assert "Accuracy was 92 percent" in result["text"]
    assert result["pages"] == 1 and result["truncated"] is False


def test_a_scanned_pdf_gives_its_page_as_a_picture():
    result = documents.extract("scan.pdf", b64(image_pdf()))
    assert result["text"] == ""
    assert len(result["images"]) == 1 and result["images"][0].startswith("data:image/jpeg;base64,")


def test_reads_a_word_document_with_a_table_and_a_screenshot():
    import docx

    document = docx.Document()
    document.add_paragraph("Step 1: open the dashboard.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Metric"
    table.rows[0].cells[1].text = "Value"
    document.add_picture(io.BytesIO(picture()))
    document.add_picture(io.BytesIO(picture(32, 32)))  # an icon: too small to be evidence
    out = io.BytesIO()
    document.save(out)
    result = documents.extract("Steps.DOCX", b64(out.getvalue()))
    assert "Step 1: open the dashboard." in result["text"] and "Metric | Value" in result["text"]
    assert len(result["images"]) == 1


def test_reads_a_text_file_and_a_data_url():
    result = documents.extract("notes.md", "data:text/markdown;base64," + b64("# Plan\nGoal: 80% resolution".encode()))
    assert result["text"] == "# Plan\nGoal: 80% resolution"


def test_long_text_is_cut_and_flagged():
    result = documents.extract("big.txt", b64(("x" * 40000).encode()))
    assert len(result["text"]) == documents.MAX_TEXT_CHARS and result["truncated"] is True


def test_rejects_unsupported_damaged_and_empty_files():
    import pytest

    for name, data, message in [
        ("old.doc", b64(b"x"), ".docx"),
        ("movie.mp4", b64(b"x"), "not supported"),
        ("broken.pdf", b64(b"not a pdf"), "could not be read"),
        ("empty.txt", b64(b""), "empty"),
        ("bad.txt", "%%%not base64%%%", "could not be read"),
    ]:
        with pytest.raises(documents.DocumentError, match=message):
            documents.extract(name, data)


def test_extract_endpoint(client, headers):
    body = {"name": "report.pdf", "data": b64(text_pdf("Hello marker"))}
    assert client.post("/api/v1/files/extract", json=body).status_code == 401
    response = client.post("/api/v1/files/extract", json=body, headers=headers)
    assert response.status_code == 200, response.text
    assert "Hello marker" in response.json()["text"]
    bad = client.post("/api/v1/files/extract", json={"name": "x.exe", "data": b64(b"x")}, headers=headers)
    assert bad.status_code == 422 and "not supported" in bad.json()["detail"]
