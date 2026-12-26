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


class TooMuchText(NotADocument):
    """The upload holds more text than could ever be kept."""


def _too_much(what: str, max_chars: int) -> TooMuchText:
    return TooMuchText(
        f"This {what} holds more text than can be kept (over {max_chars} "
        "characters; see document_token_budget). Upload the part that matters."
    )


def document_text(data: bytes, max_chars: int = 0) -> str:
    """The text of an upload: UTF-8 as it is, a PDF through its text layer.

    With ``max_chars``, reading a PDF stops once it has given that much text: a
    small file can expand into a great deal of it.
    """
    if data[:1024].lstrip().startswith(b"%PDF-"):
        return _pdf_text(data, max_chars)
    if max_chars and len(data) > 4 * max_chars + 3:
        # No character takes more than four bytes, so this is over the limit
        # whatever it says; decoding and measuring it would only cost memory.
        raise _too_much("file", max_chars)
    try:
        # ``utf-8-sig`` drops the mark that Windows editors put first.
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise NotADocument(NOT_TEXT) from error
    if "\x00" in text:
        # Decodes, but text has no NUL bytes: a binary file, or UTF-16.
        raise NotADocument(NOT_TEXT)
    if max_chars and len(text.strip()) > max_chars:
        raise _too_much("file", max_chars)
    return text


def _pdf_text(data: bytes, max_chars: int = 0) -> str:
    try:
        from pypdf import PdfReader
        from pypdf.errors import DependencyError
    except ImportError as error:
        raise NotADocument(
            "Reading PDF files needs the `pypdf` package; install it or upload "
            "the text instead."
        ) from error
    pages, size = [], 0
    try:
        reader = PdfReader(io.BytesIO(data))
        # Many PDFs are encrypted only to restrict printing or copying and open
        # without a password, which is the empty one here.
        if reader.is_encrypted and not reader.decrypt(""):
            raise NotADocument(
                "This PDF needs a password to open; upload a copy saved without one."
            )
        for page in reader.pages:
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(text)
                size += len(text)
            if max_chars and size > max_chars:
                raise _too_much("PDF", max_chars)
    except NotADocument:
        raise
    except DependencyError as error:
        raise NotADocument(
            "This PDF is encrypted in a way that needs the `cryptography` "
            "package; install it, or upload a copy saved without protection."
        ) from error
    except Exception as error:  # pypdf raises many types for a damaged file
        raise NotADocument(f"This PDF could not be read: {error}") from error
    if not pages:
        raise NotADocument(
            "This PDF has no text in it, so it is probably a scan. "
            "Upload a version with selectable text."
        )
    return "\n\n".join(pages)
