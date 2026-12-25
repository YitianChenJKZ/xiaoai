"""Turns an uploaded file into the text the model is given."""

from __future__ import annotations

import io

NOT_TEXT = (
    "Only UTF-8 text and PDF files can be uploaded, such as .txt, .md, .csv, "
    ".json or .pdf files. Convert Word documents and other formats to plain "
    "text or PDF first."
)


class NotADocument(ValueError):
    """The upload cannot be turned into text. The message says why."""


def document_text(data: bytes) -> str:
    """The text of an upload: UTF-8 as it is, a PDF through its text layer."""
    if data[:1024].lstrip().startswith(b"%PDF-"):
        return _pdf_text(data)
    try:
        # ``utf-8-sig`` drops the mark that Windows editors put first.
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise NotADocument(NOT_TEXT) from error
    if "\x00" in text:
        # Decodes, but text has no NUL bytes: a binary file, or UTF-16.
        raise NotADocument(NOT_TEXT)
    return text


def _pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise NotADocument(
            "Reading PDF files needs the `pypdf` package; install it or upload "
            "the text instead."
        ) from error
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise NotADocument("This PDF is password-protected; upload an open copy.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except NotADocument:
        raise
    except Exception as error:  # pypdf raises many types for a damaged file
        raise NotADocument(f"This PDF could not be read: {error}") from error
    text = "\n\n".join(page for page in pages if page)
    if not text:
        raise NotADocument(
            "This PDF has no text in it, so it is probably a scan. "
            "Upload a version with selectable text."
        )
    return text
