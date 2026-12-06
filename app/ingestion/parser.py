"""
File parsing — turns a source file into a list of (page_number, text) pairs.

Text and markdown files have no natural page concept, so they're returned
as a single "page" (None). PDFs are parsed page-by-page so retrieval can
cite a page number later.
"""

from pathlib import Path
from typing import List, Optional, Tuple

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class UnsupportedFileTypeError(ValueError):
    pass


def parse_file(path: Path) -> List[Tuple[Optional[int], str]]:
    ext = path.suffix.lower()

    if ext == ".pdf":
        return _parse_pdf(path)
    if ext in (".txt", ".md"):
        return _parse_text(path)

    raise UnsupportedFileTypeError(
        f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def _parse_pdf(path: Path) -> List[Tuple[Optional[int], str]]:
    # Imported lazily so the rest of the app works even if pypdf isn't
    # installed yet (e.g. only testing txt/md ingestion).
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages


def _parse_text(path: Path) -> List[Tuple[Optional[int], str]]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [(None, text)]
