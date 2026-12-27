"""Reproducible evaluation runner, psutil memory sampler, and metrics calculator."""

from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

import psutil

from app.config import BASE_DIR, settings
from app.hybrid_retrieval import HybridRetriever, get_hybrid_retriever
from app.ollama_client import OllamaClient, OllamaClientError, OllamaTimeoutError
from app.rag import PROMPT_VARIANTS, answer_question
from app.retrieval import BM25Retriever, RetrievalError, get_retriever

EVALUATION_DIR = BASE_DIR / "evaluation"
DEFAULT_QUESTIONS_PATH = EVALUATION_DIR / "questions.csv"
RAM_MEASUREMENT_METHOD = (
    "psutil process RSS (Python evaluation process + Ollama service/children + "
    "llama-server.exe runner, deduplicated by PID) and psutil.virtual_memory() total system RAM"
)
EXPECTED_DIFFICULTY_COUNTS = {"easy": 10, "hard": 10, "unanswerable": 5}
REQUIRED_QUESTION_COLUMNS = (
    "question_id",
    "difficulty",
    "question",
    "expected_answer",
    "expected_pages",
)
RESULT_COLUMNS = (
    "question_id",
    "difficulty",
    "question",
    "expected_answer",
    "expected_pages",
    "top_k",
    "retrieval_method",
    "prompt_variant",
    "actual_answer",
    "retrieved_pages",
    "cited_pages",
    "status",
    "response_time_ms",
    "python_rss_mb",
    "ollama_rss_mb",
    "combined_process_rss_mb",
    "system_ram_used_mb",
    "system_ram_percent",
    "measured_processes",
    "ram_measurement_method",
    "error_details",
    "correct",
    "hallucinated",
    "citation_correct",
    "failure_reason",
    "reviewer_notes",
)


class EvaluationError(Exception):
    """Base exception for evaluation framework errors."""


class DatasetValidationError(EvaluationError):
    """Raised when evaluation questions.csv is missing or fails schema/count checks."""


class GradingValidationError(EvaluationError):
    """Raised when manual grading columns contain invalid values."""


@dataclass(frozen=True)
class EvaluationQuestion:
    """Single validated evaluation question from questions.csv."""

    question_id: str
    difficulty: str
    question: str
    expected_answer: str
    expected_pages: str


@dataclass(frozen=True)
class MemorySample:
    """Point-in-time RAM usage distinguishing process RSS from total system RAM."""

    python_rss_mb: float
    ollama_rss_mb: float
    combined_process_rss_mb: float
    system_ram_used_mb: float
    system_ram_percent: float
    measured_processes: str
    measurement_method: str = RAM_MEASUREMENT_METHOD


def sample_memory_usage() -> MemorySample:
    """Sample Python, Ollama service/children, and llama-server RSS without double-counting."""
    current_pid = os.getpid()
    snapshots: dict[int, dict[str, Any]] = {}

    for proc in psutil.process_iter(["pid", "ppid", "name", "memory_info"]):
        try:
            info = proc.info
            pid = info.get("pid")
            mem_info = info.get("memory_info")
            if pid is None or mem_info is None:
                continue
            snapshots[int(pid)] = {
                "pid": int(pid),
                "ppid": info.get("ppid"),
                "name": str(info.get("name") or "unknown"),
                "rss": int(mem_info.rss),
            }
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    ollama_service_pids = {
        pid
        for pid, data in snapshots.items()
        if data["name"].lower().startswith("ollama")
    }
    runner_pids = {
        pid
        for pid, data in snapshots.items()
        if data["ppid"] in ollama_service_pids
        or data["name"].lower().startswith("llama-server")
        or data["name"].lower().startswith("ollama_llama_server")
    }

    if current_pid in snapshots:
        python_rss_bytes = snapshots[current_pid]["rss"]
        python_label = f"{snapshots[current_pid]['name']}({current_pid})"
    else:
        try:
            proc_self = psutil.Process(current_pid)
            python_rss_bytes = int(proc_self.memory_info().rss)
            python_label = f"{proc_self.name()}({current_pid})"
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            python_rss_bytes = 0
            python_label = f"python({current_pid})"

    # Deduplicate by PID so no process is counted twice
    ollama_target_pids = sorted((ollama_service_pids | runner_pids) - {current_pid})
    ollama_rss_bytes = sum(snapshots[pid]["rss"] for pid in ollama_target_pids)
    process_labels = [python_label] + [
        f"{snapshots[pid]['name']}({pid})" for pid in ollama_target_pids
    ]

    vm = psutil.virtual_memory()
    python_rss_mb = round(python_rss_bytes / (1024 * 1024), 2)
    ollama_rss_mb = round(ollama_rss_bytes / (1024 * 1024), 2)
    combined_rss_mb = round(python_rss_mb + ollama_rss_mb, 2)
    system_used_mb = round(vm.used / (1024 * 1024), 2)

    return MemorySample(
        python_rss_mb=python_rss_mb,
        ollama_rss_mb=ollama_rss_mb,
        combined_process_rss_mb=combined_rss_mb,
        system_ram_used_mb=system_used_mb,
        system_ram_percent=round(float(vm.percent), 2),
        measured_processes=", ".join(process_labels),
    )


def load_evaluation_questions(
    questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
    enforce_counts: bool = True,
) -> list[EvaluationQuestion]:
    """Load and validate evaluation questions from CSV."""
    target = Path(questions_path)
    if not target.is_file():
        raise DatasetValidationError(f"Evaluation questions file not found: {target}")

    with target.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing_cols = [c for c in REQUIRED_QUESTION_COLUMNS if c not in fieldnames]
        if missing_cols:
            raise DatasetValidationError(
                f"questions.csv is missing required columns: {', '.join(missing_cols)}"
            )

        questions: list[EvaluationQuestion] = []
        seen_ids: set[str] = set()

        for row_num, row in enumerate(reader, start=2):
            qid = (row.get("question_id") or "").strip()
            difficulty = (row.get("difficulty") or "").strip().lower()
            question_text = (row.get("question") or "").strip()
            expected_answer = (row.get("expected_answer") or "").strip()
            expected_pages = (row.get("expected_pages") or "").strip()

            if not qid:
                raise DatasetValidationError(f"Row {row_num}: question_id cannot be empty.")
            if qid in seen_ids:
                raise DatasetValidationError(f"Row {row_num}: duplicate question_id '{qid}'.")
            seen_ids.add(qid)

            if difficulty not in EXPECTED_DIFFICULTY_COUNTS:
                raise DatasetValidationError(
                    f"Row {row_num} ({qid}): invalid difficulty '{difficulty}'. "
                    "Must be one of: easy, hard, unanswerable."
                )
            if not question_text:
                raise DatasetValidationError(
                    f"Row {row_num} ({qid}): question text is empty. "
                    "Complete evaluation/questions.csv before running evaluation."
                )

            questions.append(
                EvaluationQuestion(
                    question_id=qid,
                    difficulty=difficulty,
                    question=question_text,
                    expected_answer=expected_answer,
                    expected_pages=expected_pages,
                )
            )

    if not questions:
        raise DatasetValidationError("questions.csv contains no questions.")

    if enforce_counts:
        counts = Counter(q.difficulty for q in questions)
        if len(questions) != 25 or any(
            counts[diff] != expected for diff, expected in EXPECTED_DIFFICULTY_COUNTS.items()
        ):
            raise DatasetValidationError(
                "questions.csv must contain exactly 25 questions "
                "(10 easy, 10 hard, 5 unanswerable). "
                f"Found: total={len(questions)}, easy={counts['easy']}, "
                f"hard={counts['hard']}, unanswerable={counts['unanswerable']}."
            )

    return questions


def get_results_path(tag: str = "baseline", output_dir: Path = EVALUATION_DIR) -> Path:
    """Return results CSV path for a given evaluation tag without overwriting baseline."""
    safe_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in tag.strip())
    if not safe_tag:
        safe_tag = "baseline"
    return output_dir / f"results_{safe_tag}.csv"


def get_metrics_path(tag: str = "baseline", output_dir: Path = EVALUATION_DIR) -> Path:
    """Return metrics JSON path for a given evaluation tag."""
    safe_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in tag.strip())
    if not safe_tag:
        safe_tag = "baseline"
    return output_dir / f"metrics_{safe_tag}.json"


def run_warmup(
    retriever: BM25Retriever | HybridRetriever,
    ollama_client: OllamaClient,
    top_k: int = settings.default_top_k,
    prompt_variant: str = "baseline",
    warmup_question: str = "What is Artificial Intelligence?",
) -> None:
    """Run a single un-scored warm-up request to load retrieval and Ollama into RAM."""
    try:
        answer_question(
            question=warmup_question,
            retriever=retriever,
            ollama_client=ollama_client,
            top_k=top_k,
            prompt_variant=prompt_variant,
        )
    except Exception:
        # Warm-up failures should not abort per-question evaluation recording
        pass


def run_evaluation(
    questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
    results_path: Path | str | None = None,
    tag: str = "baseline",
    top_k: int = settings.default_top_k,
    retrieval_method: str = "bm25",
    prompt_variant: str = "baseline",
    retriever: BM25Retriever | HybridRetriever | None = None,
    ollama_client: OllamaClient | None = None,
    chunks_path: Path | str = settings.chunks_path,
    embeddings_path: Path | str = settings.embeddings_path,
    enforce_counts: bool = True,
    perform_warmup: bool = True,
) -> Path:
    """Run sequential RAG evaluation and write each result immediately to CSV."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > settings.max_top_k:
        raise EvaluationError(
            f"top_k must be an integer between 1 and {settings.max_top_k}."
        )
    if retrieval_method not in ("bm25", "hybrid"):
        raise EvaluationError(
            f"Unsupported retrieval_method '{retrieval_method}'. Must be 'bm25' or 'hybrid'."
        )
    if prompt_variant not in PROMPT_VARIANTS:
        raise EvaluationError(
            f"Unsupported prompt_variant '{prompt_variant}'. "
            f"Must be one of: {', '.join(PROMPT_VARIANTS)}."
        )

    questions = load_evaluation_questions(questions_path, enforce_counts=enforce_counts)
    target_results = Path(results_path) if results_path else get_results_path(tag=tag)

    protected_baseline = (EVALUATION_DIR / "results_baseline.csv").resolve()
    if target_results.resolve() == protected_baseline and target_results.exists():
        raise EvaluationError(
            "Refusing to overwrite protected baseline results at "
            f"'{target_results}'. Use a new --tag (e.g., --tag baseline_memfix or --tag experiment2)."
        )

    target_results.parent.mkdir(parents=True, exist_ok=True)

    active_client = ollama_client or OllamaClient()
    if retriever is not None:
        active_retriever = retriever
    elif retrieval_method == "hybrid":
        active_retriever = get_hybrid_retriever(
            chunks_path=chunks_path,
            embeddings_path=embeddings_path,
            ollama_client=active_client,
        )
    else:
        active_retriever = get_retriever(chunks_path=chunks_path)

    if perform_warmup:
        print(
            f"Running warm-up request (method={retrieval_method}, top_k={top_k}, "
            f"prompt={prompt_variant}, excluded from scored evaluation)..."
        )
        run_warmup(active_retriever, active_client, top_k=top_k, prompt_variant=prompt_variant)

    total = len(questions)
    with target_results.open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        csvfile.flush()

        for idx, item in enumerate(questions, start=1):
            print(f"Running question {idx}/{total}")
            retrieved_pages: list[int] = []
            cited_pages: list[int] = []
            actual_answer = ""
            status = "error"
            error_details = ""
            start_time = time.perf_counter()

            try:
                hits = active_retriever.search(
                    question=item.question,
                    top_k=top_k,
                )
                retrieved_pages = list(dict.fromkeys(h.page_number for h in hits))

                rag_result = answer_question(
                    question=item.question,
                    retriever=active_retriever,
                    ollama_client=active_client,
                    top_k=top_k,
                    prompt_variant=prompt_variant,
                )
                actual_answer = rag_result.answer
                cited_pages = rag_result.page_numbers
                status = rag_result.status
                elapsed_ms = rag_result.response_time_ms
            except OllamaTimeoutError as exc:
                elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                error_details = f"TimeoutError: {exc}"
            except (OllamaClientError, RetrievalError, Exception) as exc:
                elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                error_details = f"{type(exc).__name__}: {exc}"

            mem = sample_memory_usage()
            writer.writerow(
                {
                    "question_id": item.question_id,
                    "difficulty": item.difficulty,
                    "question": item.question,
                    "expected_answer": item.expected_answer,
                    "expected_pages": item.expected_pages,
                    "top_k": top_k,
                    "retrieval_method": retrieval_method,
                    "prompt_variant": prompt_variant,
                    "actual_answer": actual_answer,
                    "retrieved_pages": ",".join(str(p) for p in retrieved_pages),
                    "cited_pages": ",".join(str(p) for p in cited_pages),
                    "status": status,
                    "response_time_ms": elapsed_ms,
                    "python_rss_mb": mem.python_rss_mb,
                    "ollama_rss_mb": mem.ollama_rss_mb,
                    "combined_process_rss_mb": mem.combined_process_rss_mb,
                    "system_ram_used_mb": mem.system_ram_used_mb,
                    "system_ram_percent": mem.system_ram_percent,
                    "measured_processes": mem.measured_processes,
                    "ram_measurement_method": mem.measurement_method,
                    "error_details": error_details,
                    "correct": "",
                    "hallucinated": "",
                    "citation_correct": "",
                    "failure_reason": "",
                    "reviewer_notes": "",
                }
            )
            csvfile.flush()

    return target_results


def _parse_binary_grade(raw_value: str | None, field_name: str, qid: str) -> int | None:
    """Parse '', '0', or '1' from manual grading columns; blank returns None."""
    cleaned = (raw_value or "").strip()
    if cleaned == "":
        return None
    if cleaned in ("0", "1"):
        return int(cleaned)
    raise GradingValidationError(
        f"Invalid value '{cleaned}' in column '{field_name}' for {qid}. Expected '', '0', or '1'."
    )


def _safe_float(raw_value: str | None) -> float | None:
    cleaned = (raw_value or "").strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def compute_metrics(
    results_csv_path: Path | str,
    output_json_path: Path | str | None = None,
    tag: str = "baseline",
) -> dict[str, Any]:
    """Compute evaluation metrics from a results CSV without hiding errors or ungraded rows."""
    target = Path(results_csv_path)
    if not target.is_file():
        raise EvaluationError(f"Results CSV file not found: {target}")

    with target.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise EvaluationError(f"Results CSV '{target}' contains no rows.")

    total = len(rows)
    easy_rows = [r for r in rows if (r.get("difficulty") or "").strip().lower() == "easy"]
    hard_rows = [r for r in rows if (r.get("difficulty") or "").strip().lower() == "hard"]
    unans_rows = [r for r in rows if (r.get("difficulty") or "").strip().lower() == "unanswerable"]
    answered_rows = [r for r in rows if (r.get("status") or "").strip().lower() == "answered"]
    error_rows = [r for r in rows if (r.get("status") or "").strip().lower() == "error"]
    timeout_rows = [
        r for r in error_rows if "timeout" in (r.get("error_details") or "").lower()
    ]

    correct_vals: list[int | None] = []
    hallucinated_vals: list[int | None] = []
    citation_vals: list[int | None] = []

    for row in rows:
        qid = (row.get("question_id") or "").strip() or "<unknown>"
        correct_vals.append(_parse_binary_grade(row.get("correct"), "correct", qid))
        hallucinated_vals.append(
            _parse_binary_grade(row.get("hallucinated"), "hallucinated", qid)
        )
        citation_vals.append(
            _parse_binary_grade(row.get("citation_correct"), "citation_correct", qid)
        )

    def _count_ones(subset: list[dict[str, str]], col: str) -> int:
        count = 0
        for row in subset:
            qid = (row.get("question_id") or "").strip() or "<unknown>"
            if _parse_binary_grade(row.get(col), col, qid) == 1:
                count += 1
        return count

    graded_correct_rows = sum(1 for v in correct_vals if v is not None)
    ungraded_correct_rows = total - graded_correct_rows
    total_correct = sum(1 for v in correct_vals if v == 1)
    total_hallucinated = sum(1 for v in hallucinated_vals if v == 1)

    easy_correct = _count_ones(easy_rows, "correct")
    hard_correct = _count_ones(hard_rows, "correct")
    unans_correct = _count_ones(unans_rows, "correct")
    answered_citation_correct = _count_ones(answered_rows, "citation_correct")

    response_times = [
        val for val in (_safe_float(r.get("response_time_ms")) for r in rows) if val is not None
    ]
    python_rss_vals = [
        val for val in (_safe_float(r.get("python_rss_mb")) for r in rows) if val is not None
    ]
    ollama_rss_vals = [
        val for val in (_safe_float(r.get("ollama_rss_mb")) for r in rows) if val is not None
    ]
    combined_rss_vals = [
        val for val in (_safe_float(r.get("combined_process_rss_mb")) for r in rows) if val is not None
    ]
    sys_ram_vals = [
        val for val in (_safe_float(r.get("system_ram_used_mb")) for r in rows) if val is not None
    ]
    sys_pct_vals = [
        val for val in (_safe_float(r.get("system_ram_percent")) for r in rows) if val is not None
    ]

    raw_top_k = (rows[0].get("top_k") or "").strip()
    recorded_top_k = int(raw_top_k) if raw_top_k.isdigit() else settings.default_top_k
    recorded_method = (rows[0].get("retrieval_method") or "").strip() or "bm25"
    recorded_prompt = (rows[0].get("prompt_variant") or "").strip() or "baseline"
    recorded_ram_method = (
        (rows[0].get("ram_measurement_method") or "").strip() or RAM_MEASUREMENT_METHOD
    )

    config_block: dict[str, Any] = {
        "model": settings.ollama_model,
        "temperature": settings.ollama_temperature,
        "num_predict": settings.ollama_num_predict,
        "retrieval_method": recorded_method,
        "prompt_variant": recorded_prompt,
        "bm25_top_k": recorded_top_k,
        "chunk_size_words": settings.chunk_size_words,
        "chunk_overlap_words": settings.chunk_overlap_words,
    }
    if recorded_method == "hybrid":
        config_block["embedding_model"] = settings.embedding_model
        config_block["hybrid_candidate_k"] = settings.hybrid_candidate_k
        config_block["rrf_k"] = settings.rrf_k

    metrics: dict[str, Any] = {
        "tag": tag,
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "results_file": target.as_posix(),
        "baseline_configuration": config_block,
        "counts": {
            "total_questions": total,
            "easy_questions": len(easy_rows),
            "hard_questions": len(hard_rows),
            "unanswerable_questions": len(unans_rows),
            "answered_responses": len(answered_rows),
            "graded_rows": graded_correct_rows,
            "ungraded_rows": ungraded_correct_rows,
            "error_count": len(error_rows),
            "timeout_count": len(timeout_rows),
        },
        "metrics": {
            "overall_accuracy": round(total_correct / total, 4),
            "easy_accuracy": round(easy_correct / len(easy_rows), 4) if easy_rows else None,
            "hard_accuracy": round(hard_correct / len(hard_rows), 4) if hard_rows else None,
            "correct_abstention_rate": (
                round(unans_correct / len(unans_rows), 4) if unans_rows else None
            ),
            "hallucination_rate": round(total_hallucinated / total, 4),
            "citation_accuracy_among_answered": (
                round(answered_citation_correct / len(answered_rows), 4)
                if answered_rows
                else None
            ),
            "mean_response_time_ms": (
                round(statistics.mean(response_times), 2) if response_times else None
            ),
            "median_response_time_ms": (
                round(statistics.median(response_times), 2) if response_times else None
            ),
            "peak_python_rss_mb": max(python_rss_vals) if python_rss_vals else None,
            "peak_ollama_rss_mb": max(ollama_rss_vals) if ollama_rss_vals else None,
            "peak_combined_process_rss_mb": (
                max(combined_rss_vals) if combined_rss_vals else None
            ),
            "peak_system_ram_used_mb": max(sys_ram_vals) if sys_ram_vals else None,
            "peak_system_ram_percent": max(sys_pct_vals) if sys_pct_vals else None,
            "ram_measurement_method": recorded_ram_method,
        },
        "metric_definitions": {
            "overall_accuracy": "sum(correct == 1) / total_questions (blank grades count as 0)",
            "easy_accuracy": "sum(correct == 1 for easy) / count(easy)",
            "hard_accuracy": "sum(correct == 1 for hard) / count(hard)",
            "correct_abstention_rate": "sum(correct == 1 for unanswerable) / count(unanswerable)",
            "hallucination_rate": "sum(hallucinated == 1) / total_questions",
            "citation_accuracy_among_answered": (
                "sum(citation_correct == 1 for status == 'answered') / count(status == 'answered')"
            ),
        },
    }

    if output_json_path is not None:
        out_path = Path(output_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics
