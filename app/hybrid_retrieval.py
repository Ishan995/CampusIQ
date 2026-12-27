"""Hybrid retrieval combining BM25 and semantic cosine search via Reciprocal Rank Fusion."""

from pathlib import Path

from app.config import settings
from app.embeddings import EmbeddingIndex
from app.ollama_client import OllamaClient
from app.retrieval import BM25Retriever, InvalidQueryError, SearchResult, get_retriever


def reciprocal_rank_fusion(
    bm25_hits: list[SearchResult],
    semantic_hits: list[SearchResult],
    rrf_k: int = settings.rrf_k,
    top_k: int = 5,
) -> list[SearchResult]:
    """Fuse BM25 and semantic rankings with equal weights and deduplicate by chunk_id."""
    if rrf_k < 1:
        raise InvalidQueryError("rrf_k must be at least 1.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise InvalidQueryError("top_k must be a positive integer.")

    fused_scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    chunk_by_id: dict[str, SearchResult] = {}

    for hit_list in (bm25_hits, semantic_hits):
        seen_in_list: set[str] = set()
        for rank_idx, hit in enumerate(hit_list, start=1):
            if hit.chunk_id in seen_in_list:
                continue
            seen_in_list.add(hit.chunk_id)

            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank_idx)
            )
            if hit.chunk_id not in best_rank or rank_idx < best_rank[hit.chunk_id]:
                best_rank[hit.chunk_id] = rank_idx
            if hit.chunk_id not in chunk_by_id:
                chunk_by_id[hit.chunk_id] = hit

    ranked_ids = sorted(
        fused_scores.keys(),
        key=lambda cid: (-fused_scores[cid], best_rank[cid], cid),
    )

    results: list[SearchResult] = []
    for cid in ranked_ids[:top_k]:
        base = chunk_by_id[cid]
        results.append(
            SearchResult(
                chunk_id=base.chunk_id,
                source=base.source,
                page_number=base.page_number,
                text=base.text,
                score=round(fused_scores[cid], 6),
            )
        )
    return results


class HybridRetriever:
    """Combines BM25 keyword retrieval and local Ollama semantic retrieval via RRF."""

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        embedding_index: EmbeddingIndex,
        ollama_client: OllamaClient | None = None,
        candidate_k: int = settings.hybrid_candidate_k,
        rrf_k: int = settings.rrf_k,
    ) -> None:
        self.bm25_retriever = bm25_retriever
        self.embedding_index = embedding_index
        self.ollama_client = ollama_client or OllamaClient()
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def search(self, question: str, top_k: int = 5) -> list[SearchResult]:
        """Retrieve candidates from BM25 and semantic search, then fuse with RRF."""
        if not isinstance(question, str) or not question.strip():
            raise InvalidQueryError("Question must be a non-empty string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > settings.max_top_k:
            raise InvalidQueryError(
                f"top_k must be an integer between 1 and {settings.max_top_k}."
            )

        bm25_hits = self.bm25_retriever.search(question=question, top_k=self.candidate_k)
        # Do NOT silently fall back to BM25 if semantic embedding fails
        semantic_hits = self.embedding_index.semantic_search(
            question=question,
            ollama_client=self.ollama_client,
            top_k=self.candidate_k,
        )

        return reciprocal_rank_fusion(
            bm25_hits=bm25_hits,
            semantic_hits=semantic_hits,
            rrf_k=self.rrf_k,
            top_k=top_k,
        )


_cached_hybrid_retriever: HybridRetriever | None = None
_cached_hybrid_key: tuple[Path, Path, str] | None = None


def get_hybrid_retriever(
    chunks_path: Path | str = settings.chunks_path,
    embeddings_path: Path | str = settings.embeddings_path,
    embedding_model: str = settings.embedding_model,
    ollama_client: OllamaClient | None = None,
) -> HybridRetriever:
    """Return a cached HybridRetriever, building/loading the embedding index once."""
    global _cached_hybrid_retriever, _cached_hybrid_key
    resolved_chunks = Path(chunks_path).resolve()
    resolved_emb = Path(embeddings_path).resolve()
    key = (resolved_chunks, resolved_emb, embedding_model)

    if _cached_hybrid_retriever is None or _cached_hybrid_key != key:
        bm25 = get_retriever(chunks_path=resolved_chunks)
        emb_index = EmbeddingIndex.build_or_load(
            chunks_path=resolved_chunks,
            embeddings_path=resolved_emb,
            embedding_model=embedding_model,
            ollama_client=ollama_client,
        )
        _cached_hybrid_retriever = HybridRetriever(
            bm25_retriever=bm25,
            embedding_index=emb_index,
            ollama_client=ollama_client,
        )
        _cached_hybrid_key = key

    return _cached_hybrid_retriever


def reset_hybrid_retriever_cache() -> None:
    """Clear the cached HybridRetriever instance."""
    global _cached_hybrid_retriever, _cached_hybrid_key
    _cached_hybrid_retriever = None
    _cached_hybrid_key = None
