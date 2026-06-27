from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader

from app_streamlit.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    PDF_FILES,
    PROCESSED_DIR,
    ensure_dirs,
)


@dataclass(frozen=True)
class DocumentPage:
    doc_id: str
    source: str
    page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    page_start: int
    page_end: int
    text: str


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(pdf_path: Path) -> list[DocumentPage]:
    reader = PdfReader(str(pdf_path))
    pages: list[DocumentPage] = []
    for index, page in enumerate(reader.pages, start=1):
        text = normalize_text(page.extract_text() or "")
        if text:
            pages.append(
                DocumentPage(
                    doc_id=pdf_path.stem,
                    source=pdf_path.name,
                    page=index,
                    text=text,
                )
            )
    return pages


def extract_all_pages(pdf_files: list[Path] | None = None) -> list[DocumentPage]:
    pages: list[DocumentPage] = []
    for pdf_path in pdf_files or PDF_FILES:
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        pages.extend(extract_pdf_pages(pdf_path))
    return pages


def chunk_pages(
    pages: list[DocumentPage],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    for page in pages:
        text = page.text
        start = 0
        local_index = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if len(piece) >= 80:
                chunk_id = f"{page.doc_id}_p{page.page:04d}_c{local_index:03d}"
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=page.doc_id,
                        source=page.source,
                        page_start=page.page,
                        page_end=page.page,
                        text=piece,
                    )
                )
            if end == len(text):
                break
            start = max(0, end - overlap)
            local_index += 1
    return chunks


def write_jsonl(path: Path, rows: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            payload = asdict(row) if hasattr(row, "__dataclass_fields__") else row
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_chunks(path: Path | None = None) -> list[Chunk]:
    chunk_path = path or (PROCESSED_DIR / "chunks.jsonl")
    chunks: list[Chunk] = []
    with chunk_path.open("r", encoding="utf-8") as f:
        for line in f:
            chunks.append(Chunk(**json.loads(line)))
    return chunks


def build_processed_files(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    pdf_files: list[Path] | None = None,
) -> tuple[list[DocumentPage], list[Chunk]]:
    ensure_dirs()
    pages = extract_all_pages(pdf_files)
    chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
    write_jsonl(PROCESSED_DIR / "pages.jsonl", pages)
    write_jsonl(PROCESSED_DIR / "chunks.jsonl", chunks)
    return pages, chunks


if __name__ == "__main__":
    pages_, chunks_ = build_processed_files()
    print(f"Extracted {len(pages_)} pages and built {len(chunks_)} chunks")
