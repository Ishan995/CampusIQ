"""Unit tests for BM25 retrieval, error handling, and POST /search endpoint."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.retrieval import (
    BM25Retriever,
    CorruptedIndexError,
    IndexNotFoundError,
    InvalidQueryError,
    get_retriever,
    reset_retriever_cache,
)


def _write_sample_chunks(path: Path) -> None:
    payload = {
        "metadata": {"source": "curriculum.pdf", "page_count": 10, "chunk_count": 4},
        "chunks": [
            {
                "id": "curriculum_p004_c001",
                "source": "curriculum.pdf",
                "page_number": 4,
                "chunk_index": 1,
                "word_count": 18,
                "text": "The B.Tech degree in AI and Data Science requires 160 credits for completion.",
            },
            {
                "id": "curriculum_p012_c001",
                "source": "curriculum.pdf",
                "page_number": 12,
                "chunk_index": 1,
                "word_count": 15,
                "text": "Course code PCC-CS401 is Machine Learning with 3 lecture hours and 1 tutorial.",
            },
            {
                "id": "curriculum_p012_c002",
                "source": "curriculum.pdf",
                "page_number": 12,
                "chunk_index": 2,
                "word_count": 14,
                "text": "Machine Learning covers supervised learning, regression, and classification algorithms.",
            },
            {
                "id": "curriculum_p025_c001",
                "source": "curriculum.pdf",
                "page_number": 25,
                "chunk_index": 1,
                "word_count": 13,
                "text": "Summer internship of 4 to 6 weeks is mandatory after semester six.",
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestBM25Retrieval(unittest.TestCase):
    def setUp(self) -> None:
        reset_retriever_cache()

    def tearDown(self) -> None:
        reset_retriever_cache()

    def test_relevant_query_returns_ranked_results_with_page_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks_file = Path(tmpdir) / "chunks.json"
            _write_sample_chunks(chunks_file)

            retriever = BM25Retriever.from_chunks_file(chunks_file)
            results = retriever.search("course code Machine Learning PCC-CS401")

            self.assertGreaterEqual(len(results), 1)
            self.assertLessEqual(len(results), 3)
            self.assertEqual(results[0].chunk_id, "curriculum_p012_c001")
            self.assertEqual(results[0].page_number, 12)
            self.assertEqual(results[0].source, "curriculum.pdf")
            self.assertGreater(results[0].score, 0.0)

            # Verify descending relevance ranking
            scores = [r.score for r in results]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_empty_and_punctuation_queries_raise_invalid_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks_file = Path(tmpdir) / "chunks.json"
            _write_sample_chunks(chunks_file)
            retriever = BM25Retriever.from_chunks_file(chunks_file)

            for bad_query in ["", "   ", "\n\t", "???"]:
                with self.assertRaises(InvalidQueryError):
                    retriever.search(bad_query)

    def test_unmatched_query_returns_empty_list_without_zero_or_negative_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks_file = Path(tmpdir) / "chunks.json"
            _write_sample_chunks(chunks_file)
            retriever = BM25Retriever.from_chunks_file(chunks_file)

            results = retriever.search("quantum entanglement astrophysics")
            self.assertEqual(results, [])

    def test_invalid_top_k_raises_invalid_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks_file = Path(tmpdir) / "chunks.json"
            _write_sample_chunks(chunks_file)
            retriever = BM25Retriever.from_chunks_file(chunks_file)

            for bad_k in [0, -2, 21, True, "3"]:
                with self.assertRaises(InvalidQueryError):
                    retriever.search("credits", top_k=bad_k)  # type: ignore[arg-type]

    def test_missing_and_corrupted_index_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            missing = tmp / "missing.json"
            with self.assertRaises(IndexNotFoundError):
                BM25Retriever.from_chunks_file(missing)

            bad_json = tmp / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(CorruptedIndexError):
                BM25Retriever.from_chunks_file(bad_json)

            bad_record = tmp / "bad_record.json"
            bad_record.write_text(
                json.dumps({"chunks": [{"id": "c1", "source": "a.pdf"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(CorruptedIndexError):
                BM25Retriever.from_chunks_file(bad_record)

    def test_cached_retriever_reuses_same_instance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks_file = Path(tmpdir) / "chunks.json"
            _write_sample_chunks(chunks_file)

            r1 = get_retriever(chunks_file)
            r2 = get_retriever(chunks_file)
            self.assertIs(r1, r2)

    def test_search_endpoint_success_and_validation(self) -> None:
        client = TestClient(app)
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks_file = Path(tmpdir) / "chunks.json"
            _write_sample_chunks(chunks_file)
            test_settings = Settings(chunks_path=chunks_file)

            with patch("app.main.settings", test_settings):
                # Valid search
                resp = client.post(
                    "/search",
                    json={"question": "How many credits are required?", "top_k": 2},
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["top_k"], 2)
                self.assertGreaterEqual(body["total_results"], 1)
                self.assertEqual(body["results"][0]["page_number"], 4)
                self.assertGreater(body["results"][0]["score"], 0.0)

                # Whitespace-only question -> 400
                resp_ws = client.post("/search", json={"question": "   "})
                self.assertEqual(resp_ws.status_code, 400)

                # Invalid top_k -> 422 from Pydantic schema
                resp_k = client.post(
                    "/search", json={"question": "credits", "top_k": 0}
                )
                self.assertEqual(resp_k.status_code, 422)


if __name__ == "__main__":
    unittest.main()
