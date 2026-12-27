"""Mocked unit tests for the CampusIQ evaluation framework and metrics calculator."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import psutil

from app.evaluation import (
    DatasetValidationError,
    EvaluationError,
    GradingValidationError,
    RESULT_COLUMNS,
    compute_metrics,
    get_metrics_path,
    get_results_path,
    load_evaluation_questions,
    run_evaluation,
    sample_memory_usage,
)
from app.ollama_client import OllamaGenerateResult, OllamaTimeoutError
from app.retrieval import BM25Retriever, reset_retriever_cache


def _write_25_questions_csv(path: Path, leave_blank_idx: int | None = None) -> None:
    rows = []
    for i in range(1, 11):
        rows.append((f"Q{i:02d}", "easy", f"Easy question {i}?", f"Easy ans {i}", "12"))
    for i in range(11, 21):
        rows.append((f"Q{i:02d}", "hard", f"Hard question {i}?", f"Hard ans {i}", "95"))
    for i in range(21, 26):
        rows.append((f"Q{i:02d}", "unanswerable", f"Unanswerable {i}?", "Abstain", ""))

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question_id", "difficulty", "question", "expected_answer", "expected_pages"])
        for idx, row in enumerate(rows):
            if leave_blank_idx is not None and idx == leave_blank_idx:
                writer.writerow([row[0], row[1], "", row[3], row[4]])
            else:
                writer.writerow(row)


def _write_mock_chunks(path: Path) -> None:
    payload = {
        "metadata": {"source": "curriculum.pdf", "page_count": 100, "chunk_count": 3},
        "chunks": [
            {
                "id": "curriculum_p012_c001",
                "source": "curriculum.pdf",
                "page_number": 12,
                "chunk_index": 1,
                "word_count": 12,
                "text": "Easy question 1 Machine Learning course code is PC208.",
            },
            {
                "id": "curriculum_p095_c001",
                "source": "curriculum.pdf",
                "page_number": 95,
                "chunk_index": 1,
                "word_count": 12,
                "text": "Hard question 11 summer internship is 4 weeks.",
            },
            {
                "id": "curriculum_p001_c001",
                "source": "curriculum.pdf",
                "page_number": 1,
                "chunk_index": 1,
                "word_count": 10,
                "text": "Artificial Intelligence curriculum overview and academic structure.",
            },
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestEvaluationFramework(unittest.TestCase):
    def setUp(self) -> None:
        reset_retriever_cache()

    def tearDown(self) -> None:
        reset_retriever_cache()

    def test_dataset_validation_accepts_25_questions_and_rejects_incomplete_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            valid_csv = tmp / "valid.csv"
            _write_25_questions_csv(valid_csv)

            loaded = load_evaluation_questions(valid_csv, enforce_counts=True)
            self.assertEqual(len(loaded), 25)

            # Blank question text must be rejected
            blank_csv = tmp / "blank.csv"
            _write_25_questions_csv(blank_csv, leave_blank_idx=0)
            with self.assertRaises(DatasetValidationError):
                load_evaluation_questions(blank_csv, enforce_counts=True)

            # Wrong difficulty counts must be rejected
            short_csv = tmp / "short.csv"
            short_csv.write_text(
                "question_id,difficulty,question,expected_answer,expected_pages\n"
                "Q01,easy,What is AI?,AI,1\n",
                encoding="utf-8",
            )
            with self.assertRaises(DatasetValidationError):
                load_evaluation_questions(short_csv, enforce_counts=True)

    def test_mocked_evaluation_runs_warmup_separately_and_records_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            q_csv = tmp / "questions.csv"
            _write_25_questions_csv(q_csv)

            chunks_file = tmp / "chunks.json"
            _write_mock_chunks(chunks_file)
            retriever = BM25Retriever.from_chunks_file(chunks_file)

            mock_client = MagicMock()
            mock_client.default_model = "qwen2.5:1.5b"

            # Warm-up succeeds, first question times out, remaining succeed
            ok_resp = OllamaGenerateResult(
                response=json.dumps(
                    {
                        "status": "answered",
                        "answer": "PC208",
                        "cited_chunk_ids": ["curriculum_p012_c001"],
                    }
                ),
                model="qwen2.5:1.5b",
                elapsed_seconds=0.1,
            )
            mock_client.generate.side_effect = [
                ok_resp,  # warm-up
                OllamaTimeoutError("Simulated timeout"),  # Q01
            ] + [ok_resp] * 24

            results_csv = tmp / "results_baseline.csv"
            run_evaluation(
                questions_path=q_csv,
                results_path=results_csv,
                retriever=retriever,
                ollama_client=mock_client,
                enforce_counts=True,
                perform_warmup=True,
            )

            with results_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

            # Warm-up is excluded; exactly 25 scored rows recorded
            self.assertEqual(len(rows), 25)
            self.assertEqual(rows[0]["status"], "error")
            self.assertIn("TimeoutError", rows[0]["error_details"])
            self.assertEqual(rows[0]["correct"], "")
            self.assertTrue(float(rows[0]["python_rss_mb"]) > 0.0)
            self.assertIn("psutil process RSS", rows[0]["ram_measurement_method"])

    def test_metrics_calculation_incomplete_grading_and_error_denominators(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            results_csv = tmp / "results_test.csv"
            metrics_json = tmp / "metrics_test.json"

            # 4 rows: 1 easy correct, 1 easy blank (ungraded), 1 hard error, 1 unanswerable correct
            sample_rows = [
                {
                    "question_id": "Q01",
                    "difficulty": "easy",
                    "question": "q1",
                    "expected_answer": "a1",
                    "expected_pages": "1",
                    "actual_answer": "a1",
                    "retrieved_pages": "1",
                    "cited_pages": "1",
                    "status": "answered",
                    "response_time_ms": "100.0",
                    "python_rss_mb": "50.0",
                    "ollama_rss_mb": "800.0",
                    "combined_process_rss_mb": "850.0",
                    "system_ram_used_mb": "4000.0",
                    "system_ram_percent": "50.0",
                    "ram_measurement_method": "psutil",
                    "error_details": "",
                    "correct": "1",
                    "hallucinated": "0",
                    "citation_correct": "1",
                    "failure_reason": "",
                    "reviewer_notes": "",
                },
                {
                    "question_id": "Q02",
                    "difficulty": "easy",
                    "question": "q2",
                    "expected_answer": "a2",
                    "expected_pages": "2",
                    "actual_answer": "a2",
                    "retrieved_pages": "2",
                    "cited_pages": "2",
                    "status": "answered",
                    "response_time_ms": "200.0",
                    "python_rss_mb": "55.0",
                    "ollama_rss_mb": "810.0",
                    "combined_process_rss_mb": "865.0",
                    "system_ram_used_mb": "4100.0",
                    "system_ram_percent": "51.0",
                    "ram_measurement_method": "psutil",
                    "error_details": "",
                    "correct": "",  # Blank grade must NOT count as correct
                    "hallucinated": "",
                    "citation_correct": "0",
                    "failure_reason": "",
                    "reviewer_notes": "",
                },
                {
                    "question_id": "Q11",
                    "difficulty": "hard",
                    "question": "q3",
                    "expected_answer": "a3",
                    "expected_pages": "3",
                    "actual_answer": "",
                    "retrieved_pages": "3",
                    "cited_pages": "",
                    "status": "error",
                    "response_time_ms": "300.0",
                    "python_rss_mb": "52.0",
                    "ollama_rss_mb": "0.0",
                    "combined_process_rss_mb": "52.0",
                    "system_ram_used_mb": "3900.0",
                    "system_ram_percent": "48.0",
                    "ram_measurement_method": "psutil",
                    "error_details": "TimeoutError: timed out",
                    "correct": "0",
                    "hallucinated": "0",
                    "citation_correct": "0",
                    "failure_reason": "timeout",
                    "reviewer_notes": "",
                },
                {
                    "question_id": "Q21",
                    "difficulty": "unanswerable",
                    "question": "q4",
                    "expected_answer": "Abstain",
                    "expected_pages": "",
                    "actual_answer": "Not found",
                    "retrieved_pages": "",
                    "cited_pages": "",
                    "status": "insufficient_evidence",
                    "response_time_ms": "150.0",
                    "python_rss_mb": "51.0",
                    "ollama_rss_mb": "800.0",
                    "combined_process_rss_mb": "851.0",
                    "system_ram_used_mb": "4050.0",
                    "system_ram_percent": "50.5",
                    "ram_measurement_method": "psutil",
                    "error_details": "",
                    "correct": "1",
                    "hallucinated": "0",
                    "citation_correct": "",
                    "failure_reason": "",
                    "reviewer_notes": "",
                },
            ]

            with results_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
                writer.writeheader()
                writer.writerows(sample_rows)

            report = compute_metrics(results_csv, output_json_path=metrics_json, tag="test")
            self.assertTrue(metrics_json.is_file())
            self.assertEqual(report["counts"]["total_questions"], 4)
            self.assertEqual(report["counts"]["ungraded_rows"], 1)
            self.assertEqual(report["counts"]["error_count"], 1)
            self.assertEqual(report["counts"]["timeout_count"], 1)

            # 2 correct out of 4 total -> 0.5 (blank Q02 did NOT count as correct)
            self.assertEqual(report["metrics"]["overall_accuracy"], 0.5)
            self.assertEqual(report["metrics"]["easy_accuracy"], 0.5)
            self.assertEqual(report["metrics"]["hard_accuracy"], 0.0)
            self.assertEqual(report["metrics"]["correct_abstention_rate"], 1.0)
            self.assertEqual(report["metrics"]["citation_accuracy_among_answered"], 0.5)
            self.assertEqual(report["metrics"]["peak_combined_process_rss_mb"], 865.0)
            self.assertEqual(report["metrics"]["mean_response_time_ms"], 187.5)
            self.assertEqual(report["metrics"]["median_response_time_ms"], 175.0)

    def test_invalid_manual_grade_raises_error_and_tags_isolate_files(self) -> None:
        self.assertNotEqual(get_results_path("baseline"), get_results_path("experiment2"))
        self.assertNotEqual(get_metrics_path("baseline"), get_metrics_path("experiment2"))

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_csv = Path(tmpdir) / "bad_grades.csv"
            row = {col: "" for col in RESULT_COLUMNS}
            row["question_id"] = "Q01"
            row["difficulty"] = "easy"
            row["correct"] = "yes"
            with bad_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
                writer.writeheader()
                writer.writerow(row)

            with self.assertRaises(GradingValidationError):
                compute_metrics(bad_csv)

    def test_configurable_top_k_stored_in_results_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            q_csv = tmp / "questions.csv"
            _write_25_questions_csv(q_csv)

            chunks_file = tmp / "chunks.json"
            _write_mock_chunks(chunks_file)
            retriever = BM25Retriever.from_chunks_file(chunks_file)

            mock_client = MagicMock()
            mock_client.default_model = "qwen2.5:1.5b"
            mock_client.generate.return_value = OllamaGenerateResult(
                response=json.dumps(
                    {
                        "status": "answered",
                        "answer": "PC208",
                        "cited_chunk_ids": ["curriculum_p012_c001"],
                    }
                ),
                model="qwen2.5:1.5b",
                elapsed_seconds=0.05,
            )

            results_csv = tmp / "results_experiment2.csv"
            run_evaluation(
                questions_path=q_csv,
                results_path=results_csv,
                tag="experiment2",
                top_k=5,
                retriever=retriever,
                ollama_client=mock_client,
                enforce_counts=True,
                perform_warmup=False,
            )

            metrics = compute_metrics(results_csv, tag="experiment2")
            self.assertEqual(metrics["baseline_configuration"]["bm25_top_k"], 5)

            with self.assertRaises(EvaluationError):
                run_evaluation(
                    questions_path=q_csv,
                    results_path=tmp / "bad.csv",
                    top_k=0,
                    retriever=retriever,
                    ollama_client=mock_client,
                )

    def test_sample_memory_usage_includes_llama_server_deduplicates_and_handles_errors(self) -> None:
        class _FakeProc:
            def __init__(self, pid, ppid, name, rss_mb, exc=None):
                self._exc = exc
                self._info = {
                    "pid": pid,
                    "ppid": ppid,
                    "name": name,
                    "memory_info": MagicMock(rss=int(rss_mb * 1024 * 1024)),
                }

            @property
            def info(self):
                if self._exc:
                    raise self._exc
                return self._info

        fake_procs = [
            _FakeProc(100, 1, "python.exe", 35.0),
            _FakeProc(200, 1, "ollama.exe", 25.0),
            _FakeProc(201, 1, "ollama app.exe", 10.0),
            _FakeProc(300, 200, "llama-server.exe", 1100.0),
            _FakeProc(300, 200, "llama-server.exe", 1100.0),  # duplicate PID must not double-count
            _FakeProc(400, 1, "chrome.exe", 500.0),  # unrelated process excluded
            _FakeProc(500, 1, "dead.exe", 0.0, exc=psutil.NoSuchProcess(500)),
        ]
        fake_vm = MagicMock(used=6000 * 1024 * 1024, percent=75.0)

        with patch("app.evaluation.os.getpid", return_value=100), patch(
            "app.evaluation.psutil.process_iter", return_value=fake_procs
        ), patch("app.evaluation.psutil.virtual_memory", return_value=fake_vm):
            sample = sample_memory_usage()

        self.assertEqual(sample.python_rss_mb, 35.0)
        self.assertEqual(sample.ollama_rss_mb, 1135.0)  # 25 + 10 + 1100 (no double-count)
        self.assertEqual(sample.combined_process_rss_mb, 1170.0)
        self.assertEqual(sample.system_ram_used_mb, 6000.0)
        self.assertEqual(sample.system_ram_percent, 75.0)
        self.assertIn("python.exe(100)", sample.measured_processes)
        self.assertIn("ollama.exe(200)", sample.measured_processes)
        self.assertIn("llama-server.exe(300)", sample.measured_processes)
        self.assertNotIn("chrome.exe", sample.measured_processes)


if __name__ == "__main__":
    unittest.main()
