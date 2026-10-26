"""PDF attached to a question: validation and text extraction (POST /api/ask/attachment).

The file is read in memory and only its text is used, for that one request: nothing is
written to disk, to ChromaDB or to the chat history (only the file name is shown)."""
import io
import logging

from src.config import settings

logger = logging.getLogger(__name__)

PDF_CONTENT_TYPES = ("application/pdf", "application/x-pdf")


class AttachmentError(Exception):
    """The attachment cannot be used; the message is shown to the user."""


def _extract_pdf_text(content: bytes) -> str:
    import pdfplumber

    with pdfplumber.open(io.BytesIO(content)) as pdf:
        return "\n".join((page.extract_text() or "") for page in pdf.pages).strip()


def validate_and_extract_pdf(filename: str, content_type: str, content: bytes) -> str:
    """The text of an uploaded PDF, cut to settings.attachment_max_chars.

    Raises AttachmentError if the file is not a PDF, is larger than
    settings.max_attachment_size_bytes, cannot be read, or has no text (e.g. a scan)."""
    is_pdf = content_type in PDF_CONTENT_TYPES or filename.lower().endswith(".pdf")
    if not is_pdf or not content.startswith(b"%PDF"):
        raise AttachmentError("Only PDF attachments are supported.")

    if len(content) > settings.max_attachment_size_bytes:
        max_mb = settings.max_attachment_size_bytes / (1024 * 1024)
        raise AttachmentError(f"The attachment is too large. The maximum size is {max_mb:.0f} MB.")

    try:
        text = _extract_pdf_text(content)
    except Exception as exc:  # noqa: BLE001 - any parser error means the file can't be used
        logger.warning("Could not read the attached PDF %r: %s", filename, exc)
        raise AttachmentError("Could not read this PDF. It may be damaged or password-protected.") from exc

    if not text:
        raise AttachmentError("No text was found in this PDF (it may be a scanned image).")

    logger.info("Attached PDF %r: %d characters of text (%d used)", filename, len(text),
                min(len(text), settings.attachment_max_chars))
    return text[: settings.attachment_max_chars]
