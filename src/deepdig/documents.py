from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path


DOCUMENT_EXTENSIONS = {
    ".csv",
    ".docx",
    ".epub",
    ".html",
    ".htm",
    ".json",
    ".md",
    ".pdf",
    ".pptx",
    ".rtf",
    ".txt",
    ".xls",
    ".xlsx",
    ".xml",
}

CONTENT_TYPE_EXTENSIONS = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/msword": ".doc",
    "application/rtf": ".rtf",
    "text/csv": ".csv",
    "text/markdown": ".md",
    "text/plain": ".txt",
}


@dataclass(frozen=True)
class DocumentConversion:
    markdown: str
    title: str
    engine: str


def suffix_for_document(url: str, content_type: str | None) -> str:
    suffix = Path(url.split("?", 1)[0]).suffix.lower()
    if suffix in DOCUMENT_EXTENSIONS:
        return suffix
    if content_type:
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type in CONTENT_TYPE_EXTENSIONS:
            return CONTENT_TYPE_EXTENSIONS[media_type]
    return ".bin"


def convert_local_document(path: Path, *, source_url: str | None = None) -> DocumentConversion:
    markdown = convert_with_markitdown(path)
    if markdown is None:
        markdown = convert_with_basic_fallback(path)
        engine = "basic"
    else:
        engine = "markitdown"
    title = Path(source_url or path.name).name or str(source_url or path)
    return DocumentConversion(markdown=markdown.strip(), title=title, engine=engine)


def convert_with_markitdown(path: Path) -> str | None:
    add_known_markitdown_paths()
    try:
        from markitdown import MarkItDown
    except Exception:
        return None
    try:
        result = MarkItDown().convert_local(str(path))
    except Exception:
        return None
    markdown = getattr(result, "markdown", None)
    if isinstance(markdown, str) and markdown.strip():
        return markdown
    text_content = getattr(result, "text_content", None)
    if isinstance(text_content, str) and text_content.strip():
        return text_content
    return None


def add_known_markitdown_paths() -> None:
    current = Path(__file__).resolve()
    for parent in current.parents:
        candidate = parent / "kb" / "markitdown" / "packages" / "markitdown" / "src"
        if candidate.exists() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
            return


def convert_with_basic_fallback(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".csv", ".json", ".xml", ".html", ".htm"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise RuntimeError(
        "document conversion requires Microsoft MarkItDown for this file type. "
        "Install markitdown or use a text-like document."
    )
