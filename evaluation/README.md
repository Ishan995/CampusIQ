# CampusIQ Evaluation Methodology

This directory contains the reproducible evaluation framework for measuring CampusIQ's local RAG performance on the AICTE Model Curriculum for AI & Data Science (2021, 157 pages, 320 chunks).

## 1. Dataset (`evaluation/questions.csv`)

`questions.csv` is a 25-question template with the following required columns:
- `question_id`: Unique identifier (`Q01`–`Q25`)
- `difficulty`: Exactly `10` `easy`, `10` `hard`, and `5` `unanswerable`
- `question`: User-authored test question
- `expected_answer`: Ground-truth reference answer from `data/curriculum.pdf` (or expected abstention for unanswerable questions)
- `expected_pages`: Physical PDF page number(s) supporting the expected answer (e.g., `95` or `122,19`; blank for unanswerable)

## 2. Baseline Configuration

The baseline evaluation preserves all existing settings unchanged:
- **Model**: `qwen2.5:1.5b` (via local Ollama at `http://127.0.0.1:11434`)
- **Temperature**: `0.0`
- **Max output tokens (`num_predict`)**: `256`
- **Retrieval**: BM25 (`rank-bm25`) with `top_k = 3`
- **Chunking**: `180` words per chunk, `30`-word overlap

## 3. Execution Protocol

1. **Warm-up Request**: A single warm-up query runs before the 25 scored questions so the BM25 index and `qwen2.5:1.5b` model are loaded into memory. Warm-up timing is excluded from scored metrics.
2. **Sequential Execution**: All 25 questions execute sequentially (`Running question 1/25` ... `Running question 25/25`), matching single-user laptop usage.
3. **Incremental Saving**: Each completed row is flushed immediately to `evaluation/results_<tag>.csv` (default: `results_baseline.csv`) so partial progress is preserved if interrupted.
4. **Memory Measurement (`psutil`)**:
   - **Process RSS**: Samples resident set size (RSS) in MB for the current Python evaluation process, Ollama service processes (`ollama.exe`, `ollama app.exe`), relevant Ollama child processes, and the `llama-server.exe` model runner, deduplicated by PID so no process is counted twice.
   - **Total System RAM**: Samples overall machine RAM usage (`used_mb`, `percent`) via `psutil.virtual_memory()`.
   - Process IDs and names are recorded in `measured_processes`. Model download/disk size is never used as RAM usage.
   - *Note on original baseline (`results_baseline.csv`)*: The initial baseline run only matched `ollama*` process names and missed `llama-server.exe` (~1117 MB RSS when loaded). Its raw measurements are preserved unchanged; re-running with `--tag baseline_memfix --top-k 3` records full process RSS.

## 4. Manual Grading Rubric

After running `scripts/run_evaluation.py`, a human reviewer fills in the manual grading columns in `results_<tag>.csv`:
- `correct`: `1` if the answer is factually accurate and complete (or properly abstained for unanswerable questions), `0` otherwise.
- `hallucinated`: `1` if the answer invents facts, course codes, credits, or references not supported by the curriculum, `0` otherwise.
- `citation_correct`: `1` if the cited page number(s) match the supporting evidence for the answer, `0` otherwise.
- `failure_reason`: Short category/note when `correct=0` (e.g., `retrieval_miss`, `model_hallucination`, `over_abstention`, `timeout`).
- `reviewer_notes`: Optional free-text observations.

Blank manual grades are **never** counted as `1` (correct), and failed/timed-out requests are **never** silently excluded from denominators.

## 5. Metric Definitions & Denominators

Computed by `scripts/compute_metrics.py` and saved to `evaluation/metrics_<tag>.json`:
- **Overall Accuracy**: `count(correct == 1) / total_questions`
- **Easy Accuracy**: `count(correct == 1 and difficulty == 'easy') / count(difficulty == 'easy')`
- **Hard Accuracy**: `count(correct == 1 and difficulty == 'hard') / count(difficulty == 'hard')`
- **Correct Abstention Rate**: `count(correct == 1 and difficulty == 'unanswerable') / count(difficulty == 'unanswerable')`
- **Hallucination Rate**: `count(hallucinated == 1) / total_questions`
- **Citation Accuracy (among answered)**: `count(citation_correct == 1 and status == 'answered') / count(status == 'answered')`
- **Response Time (Mean & Median ms)**: Computed over all questions with recorded numeric `response_time_ms`
- **Peak Measured Memory**: Maximum `python_rss_mb`, `ollama_rss_mb`, `combined_process_rss_mb`, and `system_ram_used_mb` observed across the run
- **Errors & Timeouts**: Total rows with `status == 'error'` and subset mentioning timeout

## 6. Controlled Experiment 2 (`top_k=5`)

- **Controlled Variable**: `bm25_top_k` (`3` in baseline -> `5` in Experiment 2). All other parameters (`qwen2.5:1.5b`, `temperature=0.0`, `num_predict=256`, `180/30` chunks, prompt, questions, grading rubric) remain identical.
- **Hypothesis**: Increasing `top_k` from `3` to `5` will improve retrieval recall on multi-course and summary-table questions (`Q12`, `Q13`, `Q15`)—raising hard-question accuracy and reducing hallucinations—without degrading unanswerable abstention (`100%`).
- **Context Budget**: 5 chunks × 180 words max (900 words ≈ 1,215 tokens) + prompt/question (~180 tokens) + 256 output tokens ≈ 1,650 tokens, fitting within Ollama's context window without changing inference settings (`qwen2.context_length: 32768`).

Commands (preserving original `results_baseline.csv` and `metrics_baseline.json`):
```cmd
python scripts\run_evaluation.py --tag baseline_memfix --top-k 3
python scripts\run_evaluation.py --tag experiment2 --top-k 5
python scripts\compute_metrics.py --tag baseline_memfix
python scripts\compute_metrics.py --tag experiment2
```

## 7. Experiment 3: Hybrid Retrieval (`BM25 + Semantic RRF`, `top_k=5`)

- **Controlled Variable**: `retrieval_method` (`bm25` in Experiment 2 -> `hybrid` in Experiment 3). All other parameters (`qwen2.5:1.5b`, `top_k=5`, `temperature=0.0`, `num_predict=256`, `180/30` chunks, prompt, 25 questions, grading rubric) remain identical.
- **Architecture**:
  - **BM25**: `rank-bm25` (`BM25Okapi`) retrieves up to `10` candidates.
  - **Semantic**: Local `nomic-embed-text:latest` via Ollama `/api/embed`, cached in `data/embeddings.npz` with SHA-256 document/chunk fingerprint, scored with NumPy cosine similarity to retrieve up to `10` candidates.
  - **Fusion**: Reciprocal Rank Fusion (RRF) with equal weights (`1.0`) and `rrf_k = 60`, returning the top `5` unique chunks.
  - **8 GB RAM Management**: Uses `keep_alive=0` after embedding requests to avoid keeping `nomic-embed-text:latest` and `qwen2.5:1.5b` resident simultaneously when possible. Fails explicitly on embedding errors (no silent BM25 fallback).

Command:
```cmd
python scripts\run_evaluation.py --tag experiment3 --retrieval-method hybrid --top-k 5
python scripts\compute_metrics.py --tag experiment3
```

## 8. Experiment 4: Evidence-First Prompt (`BM25`, `top_k=5`, `prompt_variant=evidence_first`)

- **Controlled Variable**: `prompt_variant` (`baseline` in V2 -> `evidence_first` in Experiment 4). All other V2 parameters (`qwen2.5:1.5b`, `BM25`, `top_k=5`, `temperature=0.0`, `num_predict=256`, `180/30` chunks, 25 questions, grading rubric) remain identical.
- **Hypothesis**: Instructing the model to match each course strictly to its code/semester/credits/hours, distinguish category totals from course credits, verify both entities in comparisons, check arithmetic operands, and keep answers concise will reduce table misreads and JSON truncation.

Command:
```cmd
python scripts\run_evaluation.py --tag experiment4 --retrieval-method bm25 --top-k 5 --prompt-variant evidence_first
python scripts\compute_metrics.py --tag experiment4
```
