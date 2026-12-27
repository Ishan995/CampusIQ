"""Standalone CLI script to ingest a PDF document into overlapping JSON chunks."""

import argparse
from pathlib import Path
import sys

# Ensure project root is on sys.path when executed directly via `python scripts\ingest_pdf.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.ingestion import IngestionError, ingest_pdf


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract text from a PDF using PyMuPDF and save overlapping word chunks."
    )
    parser.add_argument(
        "--pdf",
        default=str(settings.pdf_path),
        help="Path to the input PDF file (default: data/curriculum.pdf).",
    )
    parser.add_argument(
        "--output",
        default=str(settings.chunks_path),
        help="Path to save generated chunks JSON (default: data/chunks.json).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=settings.chunk_size_words,
        help=f"Target words per chunk (default: {settings.chunk_size_words}).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=settings.chunk_overlap_words,
        help=f"Overlapping words between consecutive chunks (default: {settings.chunk_overlap_words}).",
    )
    parser.add_argument(
        "--min-pages",
        type=int,
        default=settings.min_pdf_pages,
        help=f"Minimum required PDF page count (default: {settings.min_pdf_pages}).",
    )
    args = parser.parse_args()

    try:
        result = ingest_pdf(
            pdf_path=args.pdf,
            output_path=args.output,
            chunk_size_words=args.chunk_size,
            chunk_overlap_words=args.overlap,
            min_pages=args.min_pages,
        )
    except IngestionError as exc:
        print(f"[ERROR] Ingestion failed: {exc}")
        return 1

    meta = result.metadata
    print("PDF ingestion completed successfully.")
    print(f"Source file:      {meta.source}")
    print(f"Total pages:      {meta.page_count}")
    print(f"Non-empty pages:  {meta.non_empty_pages}")
    print(f"Empty pages:      {meta.empty_pages}")
    print(f"Total chunks:     {meta.chunk_count}")
    print(f"Chunk size/ovlp:  {meta.chunk_size_words} / {meta.chunk_overlap_words} words")
    print(f"Saved to:         {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
