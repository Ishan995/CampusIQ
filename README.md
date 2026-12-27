# CampusIQ — Private On-Device Academic Intelligence

CampusIQ is a fully local university document question-answering assistant built with **Python**, **FastAPI**, **PyMuPDF**, **BM25 (`rank-bm25`)**, and **Ollama (`qwen2.5:1.5b`)**. Every step—PDF ingestion, keyword retrieval, answer generation, citation validation, and the web UI—runs 100% locally on your machine with no cloud AI services, API keys, or external CDNs.

## Features

- **Fully Local RAG Pipeline (`POST /ask`)**: Retrieves the top 5 BM25 passages (`V2` default) and generates concise, grounded answers via local `qwen2.5:1.5b` (`temperature=0.0`, `num_predict=256`).
- **Strict Citation Validation**: Citations and physical PDF page numbers are derived exclusively from retrieved chunk metadata; model-invented chunk IDs or page numbers are never accepted.
- **Safe Refusal on Missing Evidence**: Returns `insufficient_evidence` without calling the LLM when BM25 finds no relevant passages, and instructs the model to abstain when evidence is insufficient.
- **Enterprise Web Interface (`GET /`)**: Responsive navy, white, and teal UI using plain local HTML/CSS/JS (`textContent` XSS-safe rendering), live `/health` and `/document` panels, clickable `#page=<n>` citations, and expandable supporting evidence.
- **Fixed Safe PDF Route (`GET /document/pdf`)**: Serves only the configured curriculum PDF inline without exposing arbitrary filesystem paths.
- **Reproducible Evaluation Suite (`evaluation/`)**: 25-question benchmark, `psutil` process RSS + system RAM sampling, incremental CSV saving, and automated metrics calculation.

## Architecture

```text
+------------------------------------------------------------------+
| Browser UI (static/index.html, styles.css, app.js - 100% local)  |
+------------------------------------------------------------------+
          |  GET /health   GET /document   POST /ask   GET /document/pdf
          v
+------------------------------------------------------------------+
| FastAPI Backend (app/main.py)                                    |
|  - Input validation (Pydantic) & HTTP error mapping (400/502-504)|
|  - app/rag.py: Prompt-injection sanitization + citation validator|
+------------------------------------------------------------------+
     |                                            |
     v                                            v
+-------------------------------+    +-----------------------------+
| Retrieval (app/retrieval.py)  |    | Ollama Client               |
|  - BM25Okapi (top_k=5)        |    | (app/ollama_client.py)      |
|  - data/chunks.json (320)     |    | -> http://127.0.0.1:11434   |
|  - PyMuPDF (app/ingestion.py) |    | -> qwen2.5:1.5b (temp=0.0)  |
+-------------------------------+    +-----------------------------+
```

## Model & Hardware Requirements

- **Tested Hardware**: Windows, Intel Core i5-1135G7, 8 GB RAM
- **Python**: 3.10+ (tested on Python 3.12.10)
- **Required Local Model**: `qwen2.5:1.5b` via [Ollama](https://ollama.com/) (~1.6 GB peak process RSS during inference)
- **Optional Model (Experiment 3 only)**: `nomic-embed-text:latest` — **not required** for the default CampusIQ application

## Official PDF Source & Download

- **Document**: AICTE Model Curriculum for UG Degree Course in Computer Science and Engineering (Artificial Intelligence and Data Science, 2021, 157 pages)
- **Official URL**: https://www.aicte.gov.in/sites/default/files/CS%20%28AIDS%29.pdf
- Download the PDF and save it as `data/curriculum.pdf` before running ingestion.

## Quick Setup & Launch (< 10 Minutes, Windows CMD)

1. **Pull the required local model** (one-time):
   ```cmd
   ollama pull qwen2.5:1.5b
   ```

2. **Create a virtual environment and install dependencies**:
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Ingest the curriculum PDF** (generates `data/chunks.json` with 320 chunks):
   ```cmd
   python scripts\ingest_pdf.py
   ```

4. **Run unit tests** (optional verification):
   ```cmd
   python -m unittest discover -s tests -v
   ```

5. **Launch CampusIQ**:
   ```cmd
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

6. **Open in your browser**:
   - **Web UI**: http://127.0.0.1:8000
   - **API Docs**: http://127.0.0.1:8000/docs

## Evaluation Methodology & Experiment Comparison

All four configurations were evaluated sequentially on the same 25-question dataset ([`evaluation/questions.csv`](evaluation/questions.csv): 10 easy, 10 hard, 5 unanswerable; not an independent holdout set) with `qwen2.5:1.5b`, `temperature=0.0`, `num_predict=256`, and `180/30` word chunks. See [`evaluation/README.md`](evaluation/README.md) and [`evaluation/COMPARISON_REPORT.md`](evaluation/COMPARISON_REPORT.md) for full details.

| Configuration | Accuracy | Easy | Hard | Abstention | Hallucination | Citation Acc. | Mean Latency | Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **V1** (`baseline_memfix`: BM25 `top_k=3`) | 64.0% | 90% | 20% | 100% | 20.0% | 58.82% | 11,316.44 ms | 0 |
| **V2** (`experiment2`: BM25 `top_k=5`, **Default**) | **68.0%** | **90%** | **30%** | **100%** | **16.0%** | **75.00%** | 11,423.34 ms | **0** |
| **V3** (`experiment3`: Hybrid RRF `top_k=5`) | 48.0% | 60% | 10% | 100% | 20.0% | 53.85% | 17,251.30 ms | 1 |
| **V4** (`experiment4`: BM25 `top_k=5`, `evidence_first`) | 52.0% | 70% | 10% | 100% | 16.0% | 61.54% | 17,188.98 ms | 2 |

## Known Limitations

- **Hard Multi-Table / Arithmetic Questions**: `qwen2.5:1.5b` struggles with multi-course table comparisons (`Q15`, `Q16`, `Q17`) and missed course-code retrieval when BM25 ranks syllabus continuations above tables (`Q13`).
- **256-Token Output Budget**: Verbose prompts (`V4`) or long answers (`V3 Q20`) can hit `num_predict=256` before closing JSON.
- **Single Evaluation Set**: All experiments were compared on the same 25-question benchmark rather than a separate holdout set.
- **8 GB RAM Footprint**: Running `qwen2.5:1.5b` brings total system RAM usage to ~7.1–7.4 GB (~90–93% on an 8 GB laptop).

## Reproducible Evaluation Commands

```cmd
:: V1 (BM25, top_k=3)
python scripts\run_evaluation.py --tag baseline_memfix --top-k 3
python scripts\compute_metrics.py --tag baseline_memfix

:: V2 (BM25, top_k=5 - Default)
python scripts\run_evaluation.py --tag experiment2 --top-k 5
python scripts\compute_metrics.py --tag experiment2

:: V3 (Hybrid BM25 + Semantic RRF, top_k=5; requires nomic-embed-text:latest)
python scripts\run_evaluation.py --tag experiment3 --retrieval-method hybrid --top-k 5
python scripts\compute_metrics.py --tag experiment3

:: V4 (BM25, top_k=5, evidence_first prompt)
python scripts\run_evaluation.py --tag experiment4 --retrieval-method bm25 --top-k 5 --prompt-variant evidence_first
python scripts\compute_metrics.py --tag experiment4
```
