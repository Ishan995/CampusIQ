# CampusIQ Experiment Comparison Report

## Overview & Dataset Caveat

All four configurations were evaluated sequentially on the **same 25-question dataset** ([`evaluation/questions.csv`](questions.csv): 10 easy, 10 hard, 5 unanswerable) derived from the **AICTE Model Curriculum for AI & Data Science (2021, 157 pages, 320 chunks)**. Because all configurations were explored on this single 25-question set rather than an independent holdout set, comparisons reflect observed behavior on this benchmark and should not be over-generalized without holdout validation.

All runs used `qwen2.5:1.5b` via local Ollama (`temperature=0.0`, `num_predict=256`, `180/30` word chunks) on Windows (Intel Core i5-1135G7, 8 GB RAM).

## Quantitative Comparison

| Metric | V1 (`baseline_memfix`) | V2 (`experiment2`) — **Selected Default** | V3 (`experiment3`) | V4 (`experiment4`) |
| --- | --- | --- | --- | --- |
| **Retrieval Method** | BM25 | BM25 | Hybrid (BM25 + Semantic RRF) | BM25 |
| **`top_k`** | 3 | **5** | 5 (`10+10` candidates, `rrf_k=60`) | 5 |
| **Prompt Variant** | `baseline` | **`baseline`** | `baseline` | `evidence_first` |
| **Overall Accuracy** | 64.0% (16/25) | **68.0% (17/25)** | 48.0% (12/25) | 52.0% (13/25) |
| **Easy Accuracy** | 90.0% (9/10) | **90.0% (9/10)** | 60.0% (6/10) | 70.0% (7/10) |
| **Hard Accuracy** | 20.0% (2/10) | **30.0% (3/10)** | 10.0% (1/10) | 10.0% (1/10) |
| **Correct Abstention** | 100.0% (5/5) | **100.0% (5/5)** | 100.0% (5/5) | 100.0% (5/5) |
| **Hallucination Rate** | 20.0% (5/25) | **16.0% (4/25)** | 20.0% (5/25) | 16.0% (4/25) |
| **Citation Accuracy (Answered)** | 58.82% (10/17) | **75.00% (12/16)** | 53.85% (7/13) | 61.54% (8/13) |
| **Mean Latency (ms)** | 11,316.44 | **11,423.34** | 17,251.30 | 17,188.98 |
| **Median Latency (ms)** | 10,828.94 | **11,694.33** | 15,638.61 | 16,887.86 |
| **Errors / Timeouts** | 0 / 0 | **0 / 0** | 1 / 0 (`Q20` JSON truncation) | 2 / 0 (`Q05`, `Q19` JSON truncation) |
| **Peak Combined Process RSS (MB)** | 1,622.87 | **1,642.62** | 1,503.06 | 1,497.63 |
| **Peak System RAM (MB / %)** | 7,113.20 (89.9%) | **7,362.98 (93.0%)** | 7,347.00 (92.8%) | 7,387.91 (93.3%) |

## Trade-Offs Observed

1. **V2 (`BM25`, `top_k=5`, `baseline` prompt) is the clear winner**: Raising `top_k` from `3` to `5` recovered `Q08` (`1.5 credits`) and `Q18` (`163 - 60 = 103`), improved hard accuracy (`20% -> 30%`), cut hallucinations (`20% -> 16%`), and raised citation accuracy (`58.82% -> 75.00%`) for only ~107 ms extra mean latency and zero errors.
2. **V3 (Hybrid RRF) hurt lexical precision & latency**: Semantic fusion displaced exact course-code/credit chunks on `Q04, Q06, Q09, Q11, Q14` (causing over-abstentions), added ~5.8s mean latency from per-query `nomic-embed-text:latest` embedding + `keep_alive=0` model swapping, and triggered 1 JSON truncation (`Q20`).
3. **V4 (`evidence_first` prompt) caused instruction overload on `qwen2.5:1.5b`**: The 8-rule reasoning prompt increased latency by ~5.8s, caused over-abstentions (`Q10, Q11, Q16`), and triggered 2 malformed JSON truncations (`Q05, Q19`) at the 256-token output limit.

## Three Worst Failures (on Selected Default V2) & Future Improvements

1. **Q15 (`retrieval_miss_and_hallucination`)**: BM25 missed `PC305` (`p.105`) and `PC306` (`p.116`) L/T/P rows; the 1.5B model fabricated `6L/4.5P` and `3L/4P`.
   - *Future Improvement*: Table-aware PDF extraction (e.g., PyMuPDF `find_tables()` or markdown table serialization) so course-row attributes stay intact in one chunk.
2. **Q13 (`hallucinated_course_code`)**: BM25 retrieved `PC202` (`p.92`) and ML continuation (`p.96`) but missed `p.95`/`p.18`; the model invented `PC210` for Machine Learning.
   - *Future Improvement*: Metadata-enriched chunks (prepending section/course header to continuation chunks) or lightweight BM25 field boosting on course titles/codes.
3. **Q16 & Q17 (`table_interpretation_error`)**: Even when `p.18, p.19, p.27` were retrieved, `qwen2.5:1.5b` misread multi-row semester columns (`Sem III/VII` vs `VII/VIII`, `all 6 PE in Sem VIII`).
   - *Future Improvement*: Evaluate a 3B+ local model (e.g., `qwen2.5:3b`) on higher-RAM hardware or decompose multi-course comparison queries before generation.
