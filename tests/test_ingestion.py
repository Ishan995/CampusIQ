"""Unit tests for PDF ingestion, page numbering, chunk overlap, and error handling."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import pymupdf

from app.config import Settings
from app.ingestion import (
    DocumentNotFoundError,
    DocumentValidationError,
    InvalidPDFError,
    ingest_pdf,
    split_text_into_word_chunks,
)
from app.main import app


def _create_test_pdf(path: Path, page_texts: list[str]) -> None:
    """Helper to generate a valid multi-page PDF for testing."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


class TestIngestion(unittest.TestCase):
    def test_physical_page_numbering_preserves_numbers_across_empty_pages(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pdf_path = tmp / "sample.pdf"
            out_path = tmp / "chunks.json"
            # Page 1 has text, Page 2 is empty, Page 3 has text
            _create_test_pdf(
                pdf_path,
                [
                    "Course CS101 Introduction to AI",
                    "",
                    "Course DS201 Data Science Foundations",
                ],
            )

            result = ingest_pdf(
                pdf_path=pdf_path,
                output_path=out_path,
                chunk_size_words=50,
                chunk_overlap_words=10,
                min_pages=1,
            )

            self.assertEqual(result.metadata.page_count, 3)
            self.assertEqual(result.metadata.non_empty_pages, 2)
            self.assertEqual(result.metadata.empty_pages, 1)
            self.assertEqual([c.page_number for c in result.chunks], [1, 3])
            self.assertEqual(result.chunks[0].id, "sample_p001_c001")
            self.assertEqual(result.chunks[1].id, "sample_p003_c001")
            self.assertEqual(result.chunks[0].source, "sample.pdf")

    def test_chunk_overlap_and_line_breaks_preserved(self) -> None:
        words = [f"w{i:03d}" for i in range(1, 351)]
        # Insert newlines to verify line breaks are preserved inside chunks
        lines = [" ".join(words[i : i + 10]) for i in range(0, len(words), 10)]
        text = "\n".join(lines)

        chunks = split_text_into_word_chunks(
            text,
            chunk_size_words=180,
            chunk_overlap_words=30,
        )

        self.assertEqual(len(chunks), 3)
        chunk0_words = chunks[0].split()
        chunk1_words = chunks[1].split()
        chunk2_words = chunks[2].split()

        self.assertEqual(len(chunk0_words), 180)
        self.assertEqual(len(chunk1_words), 180)
        self.assertEqual(len(chunk2_words), 50)  # 350 total; starts at word 300 -> 50 words

        # Exact 30-word overlap between consecutive chunks
        self.assertEqual(chunk0_words[-30:], chunk1_words[:30])
        self.assertEqual(chunk1_words[-30:], chunk2_words[:30])

        # Line breaks preserved
        self.assertIn("\n", chunks[0])

    def test_missing_file_raises_document_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "does_not_exist.pdf"
            with self.assertRaises(DocumentNotFoundError):
                ingest_pdf(pdf_path=missing, output_path=None)

    def test_invalid_pdf_raises_invalid_pdf_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_pdf = Path(tmpdir) / "corrupt.pdf"
            bad_pdf.write_text("not a real pdf", encoding="utf-8")
            with self.assertRaises(InvalidPDFError):
                ingest_pdf(pdf_path=bad_pdf, output_path=None, min_pages=1)

    def test_min_pages_validation_rejects_short_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            short_pdf = Path(tmpdir) / "short.pdf"
            _create_test_pdf(short_pdf, ["Page 1", "Page 2"])
            with self.assertRaises(DocumentValidationError):
                ingest_pdf(pdf_path=short_pdf, output_path=None, min_pages=40)

    def test_document_endpoint_ready_and_not_ingested(self) -> None:
        client = TestClient(app)
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks_file = Path(tmpdir) / "chunks.json"
            test_settings = Settings(chunks_path=chunks_file)

            # When chunks.json is missing
            with patch("app.main.settings", test_settings):
                resp_missing = client.get("/document")
                self.assertEqual(resp_missing.status_code, 200)
                body_missing = resp_missing.json()
                self.assertEqual(body_missing["status"], "not_ingested")
                self.assertEqual(body_missing["page_count"], 0)
                self.assertEqual(body_missing["chunk_count"], 0)

            # When chunks.json exists
            sample_payload = {
                "metadata": {
                    "source": "curriculum.pdf",
                    "page_count": 157,
                    "chunk_count": 420,
                },
                "chunks": [],
            }
            chunks_file.write_text(json.dumps(sample_payload), encoding="utf-8")

            with patch("app.main.settings", test_settings):
                resp_ready = client.get("/document")
                self.assertEqual(resp_ready.status_code, 200)
                body_ready = resp_ready.json()
                self.assertEqual(body_ready["status"], "ready")
                self.assertEqual(body_ready["source"], "curriculum.pdf")
                self.assertEqual(body_ready["page_count"], 157)
                self.assertEqual(body_ready["chunk_count"], 420)


if __name__ == "__main__":
    unittest.main()
