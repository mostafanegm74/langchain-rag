"""Load the markdown policies into LangChain Documents, one per section."""

from __future__ import annotations

import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter


def data_dir() -> Path:
    """LCRAG_DATA_DIR, else the repo's data/ (editable install), else ./data (Docker)."""
    if env := os.getenv("LCRAG_DATA_DIR"):
        return Path(env)
    repo = Path(__file__).resolve().parents[2] / "data"
    return repo if repo.is_dir() else Path.cwd() / "data"


_HEADERS = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "title"), ("##", "section")], strip_headers=True)
_WINDOWS = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)


def load_documents(docs_dir: Path | None = None) -> list[Document]:
    """Split each file by '##' section; long sections are windowed. Title and section are
    prepended to the text so each chunk carries its context into the embedding."""
    docs_dir = docs_dir or data_dir() / "docs"
    out: list[Document] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        source = path.stem  # e.g. "annual_leave.en"
        lang = source.rsplit(".", 1)[-1]
        for section in _HEADERS.split_text(path.read_text(encoding="utf-8")):
            title = section.metadata.get("title", source)
            heading = section.metadata.get("section", "")
            for piece in _WINDOWS.split_text(section.page_content):
                text = f"{title}. {heading}. {piece}" if heading else f"{title}. {piece}"
                out.append(
                    Document(
                        page_content=text,
                        metadata={"source": source, "lang": lang, "title": title, "section": heading},
                    )
                )
    return out
