"""Extract plain text from supported document formats."""

from __future__ import annotations

import io

from pypdf import PdfReader

SUPPORTED_CONTENT_TYPES = {
    "application/pdf": "pdf",
    "text/markdown": "markdown",
    "text/x-markdown": "markdown",
    "text/plain": "text",
}


class UnsupportedFileError(ValueError):
    """Raised when a file's content type cannot be parsed."""


def detect_kind(content_type: str, filename: str) -> str:
    """Resolve a normalized document kind from MIME type, falling back to extension."""
    if content_type in SUPPORTED_CONTENT_TYPES:
        return SUPPORTED_CONTENT_TYPES[content_type]
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return "pdf"
    if lower.endswith((".md", ".markdown")):
        return "markdown"
    if lower.endswith((".txt", ".text")):
        return "text"
    raise UnsupportedFileError(
        f"Unsupported file: content_type={content_type!r}, filename={filename!r}"
    )


def parse(data: bytes, kind: str) -> str:
    """Return the extracted text for the given raw bytes and document kind."""
    if kind == "pdf":
        return _parse_pdf(data)
    # Markdown and plain text are both decoded as UTF-8 text; Markdown structure
    # is preserved so the chunker can split on its headings.
    return data.decode("utf-8", errors="replace")


def _parse_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)
