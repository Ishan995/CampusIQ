"""Lightweight local BM25 document retrieval module."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from rank_bm25 import BM25Okapi

from app.config import settings


class RetrievalError(Exception):
    """Base exception for BM25 retrieval failures."""


class IndexNotFoundError(RetrievalError):
    """Raised when the chunks JSON file does not exist."""


class CorruptedIndexError(RetrievalError):
    """Raised when the chunks JSON file is malformed or contains invalid records."""


class InvalidQueryError(RetrievalError):
    """Raised when the search query or parameters are invalid."""


@dataclass(frozen=True)
class IndexedChunk:
    """Validated chunk record stored in the BM25 index."""

    chunk_id: str
    source: str
    page_number: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    """Single BM25 search hit with source metadata and relevance score."""

    chunk_id: str
    source: str
    page_number: int
    text: str
    score: float


STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def normalize_and_tokenize(text: str) -> list[str]:
    """Normalize text and tokenize while preserving numbers, course codes, and terms."""
    if not isinstance(text, str):
        return []
    lowered = text.lower()
    tokens = re.findall(r"[a-z0-9]+", lowered)
    return [tok for tok in tokens if tok not in STOPWORDS]


def load_and_validate_chunks(
    chunks_path: Path | str = settings.chunks_path,
) -> list[IndexedChunk]:
    """Load chunks from JSON and validate required fields for BM25 indexing."""
    target = Path(chunks_path)
    if not target.exists() or not target.is_file():
        raise IndexNotFoundError(
            f"Chunks index file not found at '{target}'. Run PDF ingestion first."
        )

    try:
        raw_data = json.loads(target.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise CorruptedIndexError(
            f"Chunks index file '{target}' contains invalid JSON: {exc}"
        ) from exc

    if not isinstance(raw_data, dict) or not isinstance(raw_data.get("chunks"), list):
        raise CorruptedIndexError(
            f"Chunks index file '{target}' must be a JSON object with a 'chunks' list."
        )

    raw_chunks = raw_data["chunks"]
    if not raw_chunks:
        raise CorruptedIndexError(
            f"Chunks index file '{target}' contains no chunks to index."
        )

    validated: list[IndexedChunk] = []
    for idx, item in enumerate(raw_chunks):
        if not isinstance(item, dict):
            raise CorruptedIndexError(f"Chunk at index {idx} is not a JSON object.")

        chunk_id = item.get("id")
        source = item.get("source")
        page_number = item.get("page_number")
        text = item.get("text")

        if (
            not isinstance(chunk_id, str)
            or not chunk_id.strip()
            or not isinstance(source, str)
            or not source.strip()
            or isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise CorruptedIndexError(
                f"Chunk at index {idx} is missing valid 'id', 'source', 'page_number', or 'text'."
            )

        validated.append(
            IndexedChunk(
                chunk_id=chunk_id,
                source=source,
                page_number=page_number,
                text=text,
            )
        )

    return validated


class BM25Retriever:
    """In-memory BM25 retriever built once from chunks.json and reused across queries."""

    def __init__(
        self,
        chunks: list[IndexedChunk],
        default_top_k: int = settings.default_top_k,
        max_top_k: int = settings.max_top_k,
    ) -> None:
        if not chunks:
            raise CorruptedIndexError("Cannot build BM25 index from an empty chunk list.")
        if default_top_k < 1 or default_top_k > max_top_k:
            raise InvalidQueryError(
                f"default_top_k ({default_top_k}) must be between 1 and {max_top_k}."
            )

        self.chunks = chunks
        self.default_top_k = default_top_k
        self.max_top_k = max_top_k

        tokenized_corpus = [normalize_and_tokenize(chunk.text) for chunk in chunks]
        if not any(tokenized_corpus):
            raise CorruptedIndexError("All chunks produced empty token lists.")

        self._bm25 = BM25Okapi(tokenized_corpus)

    @classmethod
    def from_chunks_file(
        cls,
        chunks_path: Path | str = settings.chunks_path,
        default_top_k: int = settings.default_top_k,
        max_top_k: int = settings.max_top_k,
    ) -> "BM25Retriever":
        """Load chunks.json, validate records, and construct a BM25Retriever."""
        chunks = load_and_validate_chunks(chunks_path)
        return cls(chunks=chunks, default_top_k=default_top_k, max_top_k=max_top_k)

    @property
    def total_chunks(self) -> int:
        """Return the number of indexed chunks."""
        return len(self.chunks)

    def search(self, question: str, top_k: int | None = None) -> list[SearchResult]:
        """Search indexed chunks for a question and return top-k positive-score results."""
        if not isinstance(question, str) or not question.strip():
            raise InvalidQueryError("Question must be a non-empty string.")

        k = self.default_top_k if top_k is None else top_k
        if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > self.max_top_k:
            raise InvalidQueryError(
                f"top_k must be an integer between 1 and {self.max_top_k}."
            )

        query_tokens = normalize_and_tokenize(question)
        if not query_tokens:
            raise InvalidQueryError(
                "Question must contain at least one alphanumeric token."
            )

        scores = self._bm25.get_scores(query_tokens)
        scored_indices = [
            (idx, float(score))
            for idx, score in enumerate(scores)
            if float(score) > 0.0
        ]
        scored_indices.sort(key=lambda pair: (-pair[1], pair[0]))

        results: list[SearchResult] = []
        for idx, score in scored_indices[:k]:
            chunk = self.chunks[idx]
            results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    score=round(score, 6),
                )
            )
        return results


_cached_retriever: BM25Retriever | None = None
_cached_chunks_path: Path | None = None


def get_retriever(chunks_path: Path | str = settings.chunks_path) -> BM25Retriever:
    """Return a cached BM25Retriever instance, building it once per chunks_path."""
    global _cached_retriever, _cached_chunks_path
    resolved_path = Path(chunks_path).resolve()

    if _cached_retriever is None or _cached_chunks_path != resolved_path:
        _cached_retriever = BM25Retriever.from_chunks_file(chunks_path=resolved_path)
        _cached_chunks_path = resolved_path

    return _cached_retriever


def reset_retriever_cache() -> None:
    """Clear the cached BM25Retriever instance (useful in tests or after re-ingestion)."""
    global _cached_retriever, _cached_chunks_path
    _cached_retriever = None
    _cached_chunks_path = None


def search_documents(
    question: str,
    top_k: int | None = None,
    chunks_path: Path | str = settings.chunks_path,
) -> list[SearchResult]:
    """Reusable convenience function that searches the cached BM25 index."""
    retriever = get_retriever(chunks_path=chunks_path)
    return retriever.search(question=question, top_k=top_k)
