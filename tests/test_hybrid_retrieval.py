"""Unit tests for local embeddings, cosine similarity, RRF fusion, and hybrid retrieval."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from app.embeddings import EmbeddingIndex, EmbeddingIndexError
from app.hybrid_retrieval import (
    HybridRetriever,
    reciprocal_rank_fusion,
    reset_hybrid_retriever_cache,
)
from app.ollama_client import OllamaConnectionError
from app.retrieval import BM25Retriever, SearchResult, reset_retriever_cache


def _write_chunks_json(path: Path, extra_text: str = "") -> None:
    payload = {
        "metadata": {
            "source": "curriculum.pdf",
            "page_count": 50,
            "chunk_count": 4,
            "chunk_size_words": 180,
            "chunk_overlap_words": 30,
        },
        "chunks": [
            {
                "id": "curriculum_p015_c001",
                "source": "curriculum.pdf",
                "page_number": 15,
                "chunk_index": 1,
                "word_count": 12,
                "text": "Total degree credits are 163 across all categories." + extra_text,
            },
            {
                "id": "curriculum_p018_c001",
                "source": "curriculum.pdf",
                "page_number": 18,
                "chunk_index": 1,
                "word_count": 12,
                "text": "PC208 Machine Learning and PC305 Applied AI course table.",
            },
            {
                "id": "curriculum_p019_c001",
                "source": "curriculum.pdf",
                "page_number": 19,
                "chunk_index": 1,
                "word_count": 12,
                "text": "Open electives have 15 credits and EEC has 16 credits.",
            },
            {
                "id": "curriculum_p095_c001",
                "source": "curriculum.pdf",
                "page_number": 95,
                "chunk_index": 1,
                "word_count": 12,
                "text": "Machine Learning syllabus covers supervised and unsupervised methods.",
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestHybridRetrieval(unittest.TestCase):
    def setUp(self) -> None:
        reset_retriever_cache()
        reset_hybrid_retriever_cache()

    def tearDown(self) -> None:
        reset_retriever_cache()
        reset_hybrid_retriever_cache()

    def test_cosine_similarity_and_embedding_cache_reuse_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            chunks_file = tmp / "chunks.json"
            emb_file = tmp / "embeddings.npz"
            _write_chunks_json(chunks_file)

            mock_client = MagicMock()
            mock_client.embed.return_value = [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.7, 0.7, 0.0],
            ]

            idx1 = EmbeddingIndex.build_or_load(
                chunks_path=chunks_file,
                embeddings_path=emb_file,
                embedding_model="nomic-embed-text:latest",
                ollama_client=mock_client,
            )
            self.assertFalse(idx1.stats.loaded_from_cache)
            self.assertEqual(idx1.stats.chunk_count, 4)
            self.assertEqual(idx1.stats.dimensions, 3)
            self.assertTrue(emb_file.is_file())
            self.assertEqual(mock_client.embed.call_count, 1)

            # Second load reuses cache without calling Ollama
            idx2 = EmbeddingIndex.build_or_load(
                chunks_path=chunks_file,
                embeddings_path=emb_file,
                embedding_model="nomic-embed-text:latest",
                ollama_client=mock_client,
            )
            self.assertTrue(idx2.stats.loaded_from_cache)
            self.assertEqual(mock_client.embed.call_count, 1)

            # Cosine similarity query matching vector [0, 1, 0] -> p.18 first
            mock_client.embed.return_value = [[0.0, 1.0, 0.0]]
            hits = idx2.semantic_search("Applied AI", ollama_client=mock_client, top_k=2)
            self.assertEqual(hits[0].chunk_id, "curriculum_p018_c001")
            self.assertEqual(hits[0].page_number, 18)
            self.assertAlmostEqual(hits[0].score, 1.0, places=4)

            # Changing chunks.json invalidates cache and triggers rebuild
            _write_chunks_json(chunks_file, extra_text=" Updated.")
            mock_client.embed.return_value = [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.7, 0.7, 0.0],
            ]
            idx3 = EmbeddingIndex.build_or_load(
                chunks_path=chunks_file,
                embeddings_path=emb_file,
                embedding_model="nomic-embed-text:latest",
                ollama_client=mock_client,
            )
            self.assertFalse(idx3.stats.loaded_from_cache)

    def test_reciprocal_rank_fusion_deduplicates_and_preserves_metadata(self) -> None:
        bm25_hits = [
            SearchResult("c1", "curriculum.pdf", 15, "text 1", 10.0),
            SearchResult("c2", "curriculum.pdf", 18, "text 2", 8.0),
            SearchResult("c1", "curriculum.pdf", 15, "text 1", 7.0),  # duplicate ignored
        ]
        sem_hits = [
            SearchResult("c3", "curriculum.pdf", 19, "text 3", 0.9),
            SearchResult("c1", "curriculum.pdf", 15, "text 1", 0.8),
        ]

        fused = reciprocal_rank_fusion(bm25_hits, sem_hits, rrf_k=60, top_k=5)
        self.assertEqual([h.chunk_id for h in fused], ["c1", "c3", "c2"])
        expected_c1 = round(1.0 / 61 + 1.0 / 62, 6)
        self.assertAlmostEqual(fused[0].score, expected_c1, places=6)
        self.assertEqual(fused[0].page_number, 15)

    def test_hybrid_retriever_does_not_silently_fallback_on_embedding_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            chunks_file = tmp / "chunks.json"
            emb_file = tmp / "embeddings.npz"
            _write_chunks_json(chunks_file)

            bm25 = BM25Retriever.from_chunks_file(chunks_file)
            mock_client = MagicMock()
            mock_client.embed.return_value = [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.5],
                [0.2, 0.8],
            ]
            emb_index = EmbeddingIndex.build_or_load(
                chunks_path=chunks_file,
                embeddings_path=emb_file,
                ollama_client=mock_client,
            )

            # Simulate Ollama outage during query embedding
            mock_client.embed.side_effect = OllamaConnectionError("Ollama down")
            hybrid = HybridRetriever(bm25, emb_index, ollama_client=mock_client)
            with self.assertRaises(EmbeddingIndexError):
                hybrid.search("Machine Learning", top_k=5)


if __name__ == "__main__":
    unittest.main()
