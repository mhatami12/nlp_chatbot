import pytest

from src.config import settings
from src.prompts.prompts import build_prompt, build_subquestion_prompt, with_attachment
from src.services.attachments import AttachmentError, validate_and_extract_pdf


def make_pdf(text: str) -> bytes:
    """A minimal one-page PDF showing `text` (built by hand, no PDF library needed)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return out


def test_valid_pdf_returns_its_text():
    text = validate_and_extract_pdf("transcript.pdf", "application/pdf", make_pdf("Final grade 1.7"))
    assert "Final grade 1.7" in text


def test_text_is_cut_to_attachment_max_chars(monkeypatch):
    monkeypatch.setattr(settings, "attachment_max_chars", 5)
    assert validate_and_extract_pdf("t.pdf", "application/pdf", make_pdf("Final grade 1.7")) == "Final"


def test_non_pdf_is_rejected():
    with pytest.raises(AttachmentError, match="Only PDF"):
        validate_and_extract_pdf("photo.png", "image/png", b"\x89PNG not a pdf")
    # a .pdf name is not enough: the content must be a PDF too
    with pytest.raises(AttachmentError, match="Only PDF"):
        validate_and_extract_pdf("fake.pdf", "application/pdf", b"hello")


def test_too_large_pdf_is_rejected(monkeypatch):
    monkeypatch.setattr(settings, "max_attachment_size_bytes", 10)
    with pytest.raises(AttachmentError, match="too large"):
        validate_and_extract_pdf("big.pdf", "application/pdf", make_pdf("Final grade 1.7"))


def test_damaged_pdf_is_rejected():
    with pytest.raises(AttachmentError, match="Could not read"):
        validate_and_extract_pdf("broken.pdf", "application/pdf", b"%PDF-1.4 not a real pdf")


def test_attachment_text_is_added_to_the_answer_prompts():
    assert with_attachment("Can I apply?", None) == "Can I apply?"
    prompt = build_prompt("Can I apply?", [], attachment_text="Final grade 1.7")
    assert prompt.user.startswith("Can I apply?") and "Final grade 1.7" in prompt.user
    assert "Final grade 1.7" not in prompt.system          # the context stays the knowledge base
    sub = build_subquestion_prompt("Can I apply?", [], attachment_text="Final grade 1.7")
    assert "Final grade 1.7" in sub.user
