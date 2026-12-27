"""Local document embedding generation, caching, and NumPy cosine similarity search."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from app.config import settings
from app.ollama_client import OllamaClient, OllamaClientError
from app.retrieval import (
    CorruptedIndexError,
    IndexedChunk,
    InvalidQueryError,
    RetrievalError,
    SearchResult,
    load_and_validate_chunks,
)


class EmbeddingIndexError(RetrievalError):
    """Raised when embedding generation, loading, or semantic search fails."""


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row vector safely to unit length."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (matrix / safe_norms).astype(np.float32)


def compute_document_fingerprint(
    chunks: list[IndexedChunk],
    chunks_metadata: dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 fingerprint of chunks and chunking configuration."""
    hasher = hashlib.sha256()
    config_snapshot = {
        "source": chunks_metadata.get("source"),
        "page_count": chunks_metadata.get("page_count"),
        "chunk_count": len(chunks),
        "chunk_size_words": chunks_metadata.get("chunk_size_words"),
        "chunk_overlap_words": chunks_metadata.get("chunk_overlap_words"),
    }
    hasher.update(json.dumps(config_snapshot, sort_keys=True).encode("utf-8"))
    for chunk in chunks:
        hasher.update(f"\n{chunk.chunk_id}|{chunk.page_number}|".encode("utf-8"))
        hasher.update(chunk.text.encode("utf-8"))
    return hasher.hexdigest()


def _load_chunks_metadata(chunks_path: Path) -> dict[str, Any]:
    """Read metadata dict from chunks.json (chunks validation happens separately)."""
    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    meta = raw.get("metadata", {})
    return meta if isinstance(meta, dict) else {}


@dataclass(frozen=True)
class EmbeddingIndexStats:
    """Summary metadata for a built or loaded embedding index."""

    embedding_model: str
    chunk_count: int
    dimensions: int
    fingerprint: str
    storage_bytes: int
    build_time_seconds: float
    loaded_from_cache: bool


class EmbeddingIndex:
    """In-memory normalized NumPy embedding matrix backed by a local .npz cache."""

    def __init__(
        self,
        chunks: list[IndexedChunk],
        normalized_matrix: np.ndarray,
        stats: EmbeddingIndexStats,
        embedding_model: str = settings.embedding_model,
    ) -> None:
        if len(chunks) != normalized_matrix.shape[0]:
            raise CorruptedIndexError(
                "Embedding row count does not match validated chunk count."
            )
        self.chunks = chunks
        self.normalized_matrix = normalized_matrix
        self.stats = stats
        self.embedding_model = embedding_model

    @classmethod
    def build_or_load(
        cls,
        chunks_path: Path | str = settings.chunks_path,
        embeddings_path: Path | str = settings.embeddings_path,
        embedding_model: str = settings.embedding_model,
        ollama_client: OllamaClient | None = None,
        batch_size: int = settings.embed_batch_size,
        keep_alive: int | str | None = settings.embed_keep_alive,
    ) -> "EmbeddingIndex":
        """Load cached embeddings if fingerprint/model match; otherwise build and persist."""
        chunks_file = Path(chunks_path)
        cache_file = Path(embeddings_path)

        chunks = load_and_validate_chunks(chunks_file)
        chunks_meta = _load_chunks_metadata(chunks_file)
        fingerprint = compute_document_fingerprint(chunks, chunks_meta)
        expected_ids = [c.chunk_id for c in chunks]

        if cache_file.is_file():
            try:
                with np.load(cache_file, allow_pickle=False) as npz:
                    stored_meta = json.loads(str(npz["metadata_json"].item()))
                    stored_ids = npz["chunk_ids"].tolist()
                    stored_matrix = np.asarray(npz["embeddings"], dtype=np.float32)

                if (
                    stored_meta.get("fingerprint") == fingerprint
                    and stored_meta.get("embedding_model") == embedding_model
                    and stored_meta.get("chunk_count") == len(chunks)
                    and stored_ids == expected_ids
                    and stored_matrix.ndim == 2
                    and stored_matrix.shape[0] == len(chunks)
                ):
                    stats = EmbeddingIndexStats(
                        embedding_model=embedding_model,
                        chunk_count=len(chunks),
                        dimensions=int(stored_matrix.shape[1]),
                        fingerprint=fingerprint,
                        storage_bytes=cache_file.stat().st_size,
                        build_time_seconds=0.0,
                        loaded_from_cache=True,
                    )
                    return cls(
                        chunks=chunks,
                        normalized_matrix=_normalize_rows(stored_matrix),
                        stats=stats,
                        embedding_model=embedding_model,
                    )
            except Exception:
                # Cache mismatch or unreadable cache triggers clean rebuild
                pass

        client = ollama_client or OllamaClient()
        start_time = time.perf_counter()
        all_vectors: list[list[float]] = []
        total = len(chunks)

        for start_idx in range(0, total, batch_size):
            batch_texts = [c.text for c in chunks[start_idx : start_idx + batch_size]]
            is_last_batch = start_idx + batch_size >= total
            batch_keep_alive = keep_alive if is_last_batch else None
            try:
                batch_vecs = client.embed(
                    batch_texts,
                    model=embedding_model,
                    keep_alive=batch_keep_alive,
                )
            except OllamaClientError as exc:
                raise EmbeddingIndexError(
                    f"Failed to generate embeddings with '{embedding_model}': {exc}"
                ) from exc

            if len(batch_vecs) != len(batch_texts):
                raise EmbeddingIndexError(
                    f"Expected {len(batch_texts)} embeddings, received {len(batch_vecs)}."
                )
            all_vectors.extend(batch_vecs)

        raw_matrix = np.asarray(all_vectors, dtype=np.float32)
        if raw_matrix.ndim != 2 or raw_matrix.shape[0] != total or raw_matrix.shape[1] == 0:
            raise EmbeddingIndexError(
                f"Invalid embedding matrix shape {raw_matrix.shape} for {total} chunks."
            )

        normalized = _normalize_rows(raw_matrix)
        build_seconds = round(time.perf_counter() - start_time, 3)

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_meta = {
            "embedding_model": embedding_model,
            "fingerprint": fingerprint,
            "chunk_count": total,
            "dimensions": int(normalized.shape[1]),
            "chunk_size_words": chunks_meta.get("chunk_size_words"),
            "chunk_overlap_words": chunks_meta.get("chunk_overlap_words"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "build_time_seconds": build_seconds,
        }
        np.savez_compressed(
            cache_file,
            embeddings=normalized,
            chunk_ids=np.asarray(expected_ids),
            metadata_json=np.asarray(json.dumps(cache_meta)),
        )

        stats = EmbeddingIndexStats(
            embedding_model=embedding_model,
            chunk_count=total,
            dimensions=int(normalized.shape[1]),
            fingerprint=fingerprint,
            storage_bytes=cache_file.stat().st_size,
            build_time_seconds=build_seconds,
            loaded_from_cache=False,
        )
        return cls(
            chunks=chunks,
            normalized_matrix=normalized,
            stats=stats,
            embedding_model=embedding_model,
        )

    def semantic_search(
        self,
        question: str,
        ollama_client: OllamaClient | None = None,
        top_k: int = settings.hybrid_candidate_k,
        keep_alive: int | str | None = settings.embed_keep_alive,
    ) -> list[SearchResult]:
        """Embed the question and return top-k chunks ranked by cosine similarity."""
        if not isinstance(question, str) or not question.strip():
            raise InvalidQueryError("Question must be a non-empty string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise InvalidQueryError("top_k must be a positive integer.")

        client = ollama_client or OllamaClient()
        try:
            vectors = client.embed(
                question.strip(),
                model=self.embedding_model,
                keep_alive=keep_alive,
            )
        except OllamaClientError as exc:
            raise EmbeddingIndexError(
                f"Semantic query embedding failed for '{self.embedding_model}': {exc}"
            ) from exc

        q_vec = np.asarray(vectors[0], dtype=np.float32)
        if q_vec.ndim != 1 or q_vec.shape[0] != self.normalized_matrix.shape[1]:
            raise EmbeddingIndexError(
                f"Query embedding dimension {q_vec.shape} does not match index "
                f"dimension {self.normalized_matrix.shape[1]}."
            )

        q_norm_val = float(np.linalg.norm(q_vec))
        if q_norm_val <= 0.0:
            return []
        q_norm = q_vec / q_norm_val

        similarities = self.normalized_matrix @ q_norm
        positive_indices = [
            (idx, float(score))
            for idx, score in enumerate(similarities.tolist())
            if float(score) > 0.0
        ]
        positive_indices.sort(key=lambda pair: (-pair[1], pair[0]))

        results: list[SearchResult] = []
        for idx, score in positive_indices[:top_k]:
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
