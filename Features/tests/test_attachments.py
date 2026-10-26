import pytest

from app.services.attachments import AttachmentError, validate_and_extract_pdf


def _make_pdf_bytes(text: str = "Hello from PDF") -> bytes:
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_validate_and_extract_pdf_returns_text_for_valid_pdf():
    content = _make_pdf_bytes("Admission fee is 70 Euro.")
    text = validate_and_extract_pdf("transcript.pdf", "application/pdf", content)
    assert "Admission fee is 70 Euro." in text


def test_validate_and_extract_pdf_rejects_non_pdf_content_type():
    with pytest.raises(AttachmentError, match="Only PDF attachments"):
        validate_and_extract_pdf("photo.png", "image/png", b"not a pdf")


def test_validate_and_extract_pdf_rejects_oversized_file(monkeypatch):
    import app.services.attachments as attachments_module

    monkeypatch.setattr(attachments_module.settings, "max_attachment_size_bytes", 10)
    content = _make_pdf_bytes("This text makes the file bigger than ten bytes.")
    with pytest.raises(AttachmentError, match="too large"):
        validate_and_extract_pdf("big.pdf", "application/pdf", content)


def test_validate_and_extract_pdf_rejects_corrupted_pdf():
    with pytest.raises(AttachmentError, match="Could not read this PDF"):
        validate_and_extract_pdf("broken.pdf", "application/pdf", b"%PDF-1.4 not a real pdf")
