"""Reusable PDF ingestion and word-window chunking module using PyMuPDF."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import pymupdf

from app.config import settings


class IngestionError(Exception):
    """Base exception for PDF ingestion failures."""


class DocumentNotFoundError(IngestionError):
    """Raised when the target PDF or chunks file does not exist."""


class InvalidPDFError(IngestionError):
    """Raised when the file cannot be opened or parsed as a valid PDF."""


class DocumentValidationError(IngestionError):
    """Raised when document or chunking parameters fail validation."""


@dataclass(frozen=True)
class DocumentChunk:
    """Single text chunk extracted from a physical PDF page."""

    id: str
    source: str
    page_number: int
    chunk_index: int
    word_count: int
    text: str


@dataclass(frozen=True)
class IngestionMetadata:
    """Summary metadata for an ingested PDF document."""

    source: str
    source_path: str
    page_count: int
    non_empty_pages: int
    empty_pages: int
    chunk_count: int
    chunk_size_words: int
    chunk_overlap_words: int
    ingested_at: str


@dataclass(frozen=True)
class IngestionResult:
    """Complete output of PDF ingestion."""

    metadata: IngestionMetadata
    chunks: list[DocumentChunk]


def normalize_page_text(raw_text: str) -> str:
    """Clean excessive whitespace while preserving line breaks, numbers, and table layout."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_text_into_word_chunks(
    text: str,
    chunk_size_words: int = settings.chunk_size_words,
    chunk_overlap_words: int = settings.chunk_overlap_words,
) -> list[str]:
    """Split text into overlapping word windows while preserving original line breaks."""
    if chunk_size_words <= 0:
        raise DocumentValidationError("chunk_size_words must be greater than 0.")
    if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
        raise DocumentValidationError(
            "chunk_overlap_words must be >= 0 and strictly less than chunk_size_words."
        )

    cleaned = text.strip()
    if not cleaned:
        return []

    word_matches = list(re.finditer(r"\S+", cleaned))
    total_words = len(word_matches)
    if total_words == 0:
        return []

    step = chunk_size_words - chunk_overlap_words
    chunks: list[str] = []
    start_idx = 0

    while start_idx < total_words:
        end_idx = min(start_idx + chunk_size_words, total_words)
        char_start = word_matches[start_idx].start()
        char_end = word_matches[end_idx - 1].end()
        chunk_text = cleaned[char_start:char_end].strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end_idx >= total_words:
            break
        start_idx += step

    return chunks


def _sanitize_id_stem(filename: str) -> str:
    stem = Path(filename).stem.lower()
    sanitized = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return sanitized or "document"


def ingest_pdf(
    pdf_path: Path | str = settings.pdf_path,
    output_path: Path | str | None = settings.chunks_path,
    chunk_size_words: int = settings.chunk_size_words,
    chunk_overlap_words: int = settings.chunk_overlap_words,
    min_pages: int = settings.min_pdf_pages,
) -> IngestionResult:
    """Extract text page-by-page from a PDF, chunk it, and optionally save to JSON."""
    source_path = Path(pdf_path)
    if not source_path.exists() or not source_path.is_file():
        raise DocumentNotFoundError(f"PDF file not found: {source_path}")

    if chunk_size_words <= 0:
        raise DocumentValidationError("chunk_size_words must be greater than 0.")
    if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
        raise DocumentValidationError(
            "chunk_overlap_words must be >= 0 and strictly less than chunk_size_words."
        )
    if min_pages < 1:
        raise DocumentValidationError("min_pages must be at least 1.")

    try:
        doc = pymupdf.open(source_path)
    except Exception as exc:
        raise InvalidPDFError(f"Failed to open PDF '{source_path}': {exc}") from exc

    try:
        page_count = len(doc)
        if page_count < min_pages:
            raise DocumentValidationError(
                f"PDF '{source_path.name}' has {page_count} pages, "
                f"which is below the required minimum of {min_pages} pages."
            )

        id_stem = _sanitize_id_stem(source_path.name)
        chunks: list[DocumentChunk] = []
        non_empty_pages = 0
        empty_pages = 0

        for page_idx in range(page_count):
            page_number = page_idx + 1  # Preserve physical 1-based PDF page number
            try:
                raw_text = doc[page_idx].get_text("text")
            except Exception as exc:
                raise InvalidPDFError(
                    f"Failed to extract text from page {page_number} of '{source_path}': {exc}"
                ) from exc

            normalized = normalize_page_text(raw_text)
            if not normalized:
                empty_pages += 1
                continue

            non_empty_pages += 1
            page_chunks = split_text_into_word_chunks(
                normalized,
                chunk_size_words=chunk_size_words,
                chunk_overlap_words=chunk_overlap_words,
            )
            for chunk_idx, chunk_text in enumerate(page_chunks, start=1):
                word_count = len(re.findall(r"\S+", chunk_text))
                chunk_id = f"{id_stem}_p{page_number:03d}_c{chunk_idx:03d}"
                chunks.append(
                    DocumentChunk(
                        id=chunk_id,
                        source=source_path.name,
                        page_number=page_number,
                        chunk_index=chunk_idx,
                        word_count=word_count,
                        text=chunk_text,
                    )
                )
    finally:
        doc.close()

    metadata = IngestionMetadata(
        source=source_path.name,
        source_path=source_path.as_posix(),
        page_count=page_count,
        non_empty_pages=non_empty_pages,
        empty_pages=empty_pages,
        chunk_count=len(chunks),
        chunk_size_words=chunk_size_words,
        chunk_overlap_words=chunk_overlap_words,
        ingested_at=datetime.now(timezone.utc).isoformat(),
    )
    result = IngestionResult(metadata=metadata, chunks=chunks)

    if output_path is not None:
        save_chunks(result, Path(output_path))

    return result


def save_chunks(result: IngestionResult, output_path: Path | str = settings.chunks_path) -> Path:
    """Persist ingestion metadata and chunks as formatted JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "metadata": asdict(result.metadata),
        "chunks": [asdict(chunk) for chunk in result.chunks],
    }
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def load_chunks_file(chunks_path: Path | str = settings.chunks_path) -> dict[str, Any]:
    """Load the saved chunks JSON file and validate its top-level structure."""
    target = Path(chunks_path)
    if not target.exists() or not target.is_file():
        raise DocumentNotFoundError(
            f"Chunks file not found at '{target}'. Run ingestion first."
        )
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise InvalidPDFError(f"Chunks file '{target}' contains invalid JSON: {exc}") from exc

    if not isinstance(data, dict) or "metadata" not in data or "chunks" not in data:
        raise InvalidPDFError(
            f"Chunks file '{target}' is missing required 'metadata' or 'chunks' keys."
        )
    return data
