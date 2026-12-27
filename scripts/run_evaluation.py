"""Runnable CLI script to execute sequential RAG evaluation on evaluation/questions.csv."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.evaluation import DEFAULT_QUESTIONS_PATH, EvaluationError, get_results_path, run_evaluation
from app.rag import PROMPT_VARIANTS


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run CampusIQ sequential RAG evaluation and save incremental results."
    )
    parser.add_argument(
        "--questions",
        default=str(DEFAULT_QUESTIONS_PATH),
        help="Path to evaluation questions CSV (default: evaluation/questions.csv).",
    )
    parser.add_argument(
        "--tag",
        default="baseline",
        help="Run tag used to name results_<tag>.csv (default: baseline).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.default_top_k,
        help=f"Number of chunks to retrieve per question (default: {settings.default_top_k}).",
    )
    parser.add_argument(
        "--retrieval-method",
        choices=["bm25", "hybrid"],
        default="bm25",
        help="Retrieval method: 'bm25' or 'hybrid' (default: bm25).",
    )
    parser.add_argument(
        "--prompt-variant",
        choices=list(PROMPT_VARIANTS.keys()),
        default="baseline",
        help="Prompt variant to use for generation (default: baseline).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional explicit output CSV path (overrides --tag).",
    )
    args = parser.parse_args()

    results_path = Path(args.output) if args.output else get_results_path(tag=args.tag)

    try:
        saved_path = run_evaluation(
            questions_path=args.questions,
            results_path=results_path,
            tag=args.tag,
            top_k=args.top_k,
            retrieval_method=args.retrieval_method,
            prompt_variant=args.prompt_variant,
            enforce_counts=True,
            perform_warmup=True,
        )
    except EvaluationError as exc:
        print(f"[ERROR] Evaluation aborted: {exc}")
        return 1

    print(f"Evaluation completed. Results saved to: {saved_path}")
    print("Next step: Fill in manual grading columns (correct, hallucinated, citation_correct),")
    print(f"then run: python scripts\\compute_metrics.py --tag {args.tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
