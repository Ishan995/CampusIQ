"""Runnable CLI script to compute metrics from an evaluation results CSV."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation import (
    EvaluationError,
    compute_metrics,
    get_metrics_path,
    get_results_path,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute CampusIQ evaluation metrics from results_<tag>.csv."
    )
    parser.add_argument(
        "--tag",
        default="baseline",
        help="Run tag to read results_<tag>.csv and write metrics_<tag>.json (default: baseline).",
    )
    parser.add_argument(
        "--results",
        default=None,
        help="Optional explicit results CSV path (overrides --tag).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional explicit output JSON path (overrides --tag).",
    )
    args = parser.parse_args()

    results_path = Path(args.results) if args.results else get_results_path(tag=args.tag)
    metrics_path = Path(args.output) if args.output else get_metrics_path(tag=args.tag)

    try:
        metrics = compute_metrics(
            results_csv_path=results_path,
            output_json_path=metrics_path,
            tag=args.tag,
        )
    except EvaluationError as exc:
        print(f"[ERROR] Metrics calculation failed: {exc}")
        return 1

    print(f"Metrics saved to: {metrics_path}")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
