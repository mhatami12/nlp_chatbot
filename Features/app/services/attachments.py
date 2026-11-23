import logging

from app.config import settings

logger = logging.getLogger(__name__)


class AttachmentError(Exception):
    """Raised when an uploaded attachment cannot be validated or processed."""


def _extract_pdf_text(content: bytes) -> str:
    import fitz  # PyMuPDF

    with fitz.open(stream=content, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc).strip()


def validate_and_extract_pdf(filename: str, content_type: str, content: bytes) -> str:
    """Validates an uploaded PDF attachment and returns its extracted text.

    Raises AttachmentError with a user-facing message if the file is not a
    PDF, exceeds the configured size limit, or contains no extractable text.
    """
    is_pdf = content_type in settings.allowed_attachment_content_types or filename.lower().endswith(".pdf")
    if not is_pdf:
        raise AttachmentError("Only PDF attachments are supported right now.")

    if len(content) > settings.max_attachment_size_bytes:
        max_mb = settings.max_attachment_size_bytes / (1024 * 1024)
        raise AttachmentError(f"Attachment is too large. The maximum size is {max_mb:.0f} MB.")

    try:
        text = _extract_pdf_text(content)
    except Exception as exc:
        logger.warning("Failed to parse uploaded PDF %r: %s", filename, exc)
        raise AttachmentError("Could not read this PDF. It may be corrupted or password-protected.") from exc

    if not text:
        raise AttachmentError("No extractable text was found in this PDF (it may be a scanned image).")

    logger.info("Extracted %d chars of text from uploaded attachment %r", len(text), filename)
    return text
