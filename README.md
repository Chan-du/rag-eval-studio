# 🔎 RAG Eval Studio

[![CI](https://github.com/Chan-du/rag-eval-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/Chan-du/rag-eval-studio/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39%2B-FF4B4B.svg)](https://streamlit.io/)
[![CLI: rag-eval](https://img.shields.io/badge/CLI-rag--eval-purple.svg)](#cli-reference-rag-eval)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**RAG Eval Studio** is an end-to-end **Hybrid RAG, Evaluation, Experiment Tracking & CI Quality Gate Toolkit** (Python SDK + `rag-eval` CLI + Streaming FastAPI Service + 6-Tab Streamlit Workbench).

Point it at **any folder of PDFs, Markdown, TXT, JSON/JSONL, CSV, or source code**. It runs **100% offline with zero API keys** by default—and plugs seamlessly into **OpenAI**, **Google Gemini**, **Ollama**, and **Cohere Rerank** via environment variables.

---

## Why Engineers Use RAG Eval Studio

| Production RAG Challenge | Built-In Solution |
| :--- | :--- |
| **"Which retriever + chunker actually wins on our docs?"** | Benchmark `bm25`, `vector`, `hybrid` (RRF), and `hybrid_rerank` across `fixed`, `section`, and `semantic` chunkers (`rag-eval benchmark` & `rag-eval sweep`). |
| **"How do we catch hallucinations & misattributed citations?"** | Sentence-level **Faithfulness**, **Citation Attribution** (verifies each cited sentence against the exact chunk `[i]` it references), **Abstention Accuracy** on unanswerable queries, and optional **LLM-as-a-Judge**. |
| **"How do we prevent RAG regressions in PRs?"** | Drop `rag-eval gate` and `rag-eval diff baseline.json latest.json` into GitHub Actions CI—complete with automatic GitHub Job Summaries and downloadable HTML benchmark reports. |
| **"How do we bridge vocabulary mismatch & cut gateway latency?"** | Built-in **Pseudo-Relevance Feedback (PRF)** & **HyDE** query expansion, **Context Packing** (dedup + token budget + Lost-in-the-Middle ordering), and a thread-safe **LRU/TTL Query Cache** with `/metrics` telemetry. |
| **"How do we track experiment runs over time without heavy infra?"** | Zero-dependency **SQLite Experiment Tracker** (`rag-eval history`, `GET /experiments`) recording git SHA, chunking config, strategy, and metrics on every run. |
| **"We don't have a golden evaluation dataset yet."** | Run `rag-eval generate-eval --corpus ./your-docs` to bootstrap a starter golden Q&A dataset (including unanswerable tests) in seconds. |

---

## Architecture

```mermaid
flowchart LR
    A[PDF · MD · TXT · JSONL · CSV · Code] --> B[Chunker\nFixed · Section · Semantic]
    B --> S[(Disk Index Store\nJSON + Compressed NPZ)]
    B --> C1[BM25+ Lexical Index\n+ Metadata Filters]
    B --> C2[Dense Vector Index\nLocal SVD / OpenAI / Gemini / Ollama]
    Q[Query + Filters] --> QT[Query Transform\nNone · PRF · HyDE]
    QT --> C1
    QT --> C2
    C1 --> D[Weighted RRF Fusion]
    C2 --> D
    D --> R[Stage-2 Reranker\nCross-Signal / Cohere v3.5]
    R --> P[Context Packer\nDedup · Token Budget · Lost-in-Middle]
    P --> E[Grounded LLM Provider\nLocal / OpenAI / Gemini / Ollama]
    E --> CACHE[LRU / TTL Query Cache]
    CACHE --> H[CLI · FastAPI SSE API · 6-Tab Streamlit Studio]
    E --> G[Eval & MLOps Suite\nIR Metrics · Citation Attribution · HTML Reports\nSQLite Tracker · Sweeps · CI Gates]
```

---

## Benchmark Results (28-Sample Hard Eval Suite)

Measured on the bundled 10-document AI/ML engineering corpus (40 chunks) and 28 golden evaluation samples covering **single-hop technical queries, multi-hop synthesis, paraphrased vocabulary-mismatch queries, and 3 unanswerable negative tests** (`rag-eval benchmark --top-k 4`):

| Strategy | Top-K | Hit@K | Recall@K | Prec@K | MRR | NDCG@K | Faithfulness | Cite Attr. | ROUGE-L | Abstention | Avg / P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 4 | 1.000 | 1.000 | 0.520 | 1.000 | 1.000 | 1.000 | 1.000 | 0.257 | 1.000 | 0.23 / 0.30 |
| `vector` | 4 | 1.000 | 1.000 | 0.520 | 0.953 | 0.965 | 1.000 | 1.000 | 0.248 | 1.000 | 0.49 / 0.56 |
| `hybrid` | 4 | 1.000 | 1.000 | 0.507 | 0.980 | 0.985 | 1.000 | 1.000 | 0.243 | 1.000 | 0.54 / 0.61 |
| `hybrid_rerank` | 4 | 1.000 | 0.980 | **0.523** | 0.980 | 0.970 | 1.000 | 1.000 | 0.253 | 1.000 | 0.79 / 0.87 |

**Chunking Ablation Insight (`rag-eval sweep --chunking-strategies fixed,section,semantic`)**: Across 18 tested configurations (`chunk_size` ∈ {350, 450}, `alpha` ∈ {0.25, 0.5, 0.75}), **section-aware** and **semantic-breakpoint** chunking claim all top 10 spots (`0.9804` composite score at `chunk_size=450`), consistently outperforming naive `fixed`-character windows.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/Chan-du/rag-eval-studio.git
cd rag-eval-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. CLI Reference (`rag-eval`)

```bash
# 1. Ingest any folder (PDF/MD/TXT/JSONL/CSV/Code) with semantic or section chunking
rag-eval ingest ./data/corpus --chunking semantic --chunk-size 450 --index-dir .rag_index

# 2. Query with 2-stage reranking, PRF query expansion, and metadata filtering
rag-eval query "How do KV caching and PagedAttention optimize LLM memory?" \
  --strategy hybrid_rerank --transform prf --filter category=inference

# 3. Benchmark all 4 strategies, log to SQLite tracker, and export JSON + Markdown + HTML
rag-eval benchmark --top-k 4 --track --tag v0.3-baseline \
  --output reports/baseline.json --markdown reports/baseline.md --html reports/report.html

# 4. Generate a standalone dark-mode executive HTML report in one command
rag-eval report --output reports/benchmark_report.html

# 5. View logged experiment runs over time (with git SHA, chunker & metrics)
rag-eval history --limit 20

# 6. Enforce CI/CD quality thresholds (exits 1 on failure)
rag-eval gate --strategy hybrid_rerank \
  --min-recall 0.90 --min-mrr 0.90 --min-faithfulness 0.90 --min-abstention 0.90

# 7. Compare candidate run against baseline & flag regressed questions
rag-eval diff reports/baseline.json reports/candidate.json --tolerance 0.02

# 8. Grid-search chunking modes, chunk sizes, alphas, and top_k
rag-eval sweep --chunking-strategies fixed,section,semantic --chunk-sizes 350,450 --alphas 0.25,0.5,0.75 --top-ks 4

# 9. Bootstrap a golden eval JSON dataset from your own documents
rag-eval generate-eval --corpus ./my_docs --output my_eval_dataset.json --max-samples 15
```

### 3. Python SDK Examples

Runnable end-to-end scripts are included in [`examples/`](examples/):

```bash
python examples/quickstart_python_sdk.py     # Hybrid RAG + PRF + Cache + HTML report
python examples/custom_corpus_ci_gate.py     # Custom docs + synthetic eval + CI gate
```

### 4. Launch the 6-Tab Streamlit Studio

```bash
streamlit run src/rag_eval_studio/ui/app.py
```

1. **💬 Playground & A/B Diff** — Query with PRF/HyDE + metadata filters or compare two strategies side-by-side.
2. **📊 Evaluation & HTML Report** — Run 4-strategy benchmarks, pin baselines, inspect failure modes, and download standalone HTML / JSON / Markdown reports.
3. **🧪 Hyperparameter Sweep** — Grid-search `fixed` vs `section` vs `semantic` chunkers, `chunk_size`, `alpha`, and `top_k` with Pareto scatter plots.
4. **📈 Experiment History** — Inspect logged SQLite runs and NDCG@K trends over time.
5. **✨ Synthetic Eval Generator** — One-click golden Q&A generation & JSON download.
6. **📚 Knowledge Base Manager** — Upload PDFs/Markdown/CSV/JSONL, re-chunk live, delete docs, and save/reload `.rag_index/`.

### 5. Launch the FastAPI Service (with SSE Streaming & Telemetry)

```bash
uvicorn rag_eval_studio.api.main:app --reload --port 8000
```

Interactive OpenAPI docs live at `http://localhost:8000/docs`.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Index stats, active chunker, LLM, embedder, and reranker info |
| `GET` | `/metrics` | Live observability (total queries, cache hit rate, P50/P95 latency, abstention rate) |
| `GET` | `/documents` | List indexed documents, metadata, and chunk counts |
| `POST` | `/documents/ingest` | Upsert JSON document into live index |
| `POST` | `/documents/upload` | Multipart upload (`.pdf`, `.md`, `.txt`, `.json`, `.jsonl`, `.csv`, code) |
| `DELETE` | `/documents/{doc_id}` | Delete a document and rebuild indices |
| `POST` | `/index/save` & `/index/load` | Persist or restore `.rag_index/` on disk |
| `POST` | `/query` | Hybrid RAG query with `strategy`, `query_transform`, `filters`, and caching |
| `POST` | `/query/stream` | **Server-Sent Events (SSE)** streaming (`retrieval` → `token` → `done`) |
| `POST` | `/query/batch` | Batch RAG queries in a single request |
| `POST` | `/evaluate` | Multi-strategy benchmark (+ optional LLM-as-a-Judge & SQLite logging) |
| `POST` | `/sweep` | Hyperparameter & chunking grid search |
| `POST` | `/eval-dataset/generate` | Generate a synthetic golden eval dataset from the live index |
| `GET` | `/experiments` | Query SQLite experiment tracker run history |

### 6. Plug In Live Providers (Optional)

Copy `.env.example` to `.env` to activate external LLMs, embeddings, or Cohere Rerank:

```bash
cp .env.example .env
# LLM_PROVIDER=openai | gemini | ollama | local
# EMBEDDING_PROVIDER=openai | gemini | ollama | local
# COHERE_API_KEY=...  # upgrades Stage-2 reranker to Cohere Rerank v3.5
```

### 7. Run with Docker Compose

```bash
docker compose up --build
```

- FastAPI API: `http://localhost:8000/docs`
- Streamlit Studio: `http://localhost:8501`

---

## Project Structure

```text
rag-eval-studio/
├── data/
│   ├── corpus/                    # 10 production AI/ML guides with YAML frontmatter metadata
│   └── eval_dataset.json          # 28 golden Q&A pairs (single-hop, multi-hop, paraphrased, unanswerable)
├── examples/                      # Runnable Python SDK quickstart & custom CI gate scripts
├── src/rag_eval_studio/
│   ├── ingestion/chunker.py       # PDF/MD/TXT/JSONL/CSV/code loaders + fixed/section/semantic chunkers
│   ├── storage.py                 # Safe JSON + compressed NPZ disk index persistence
│   ├── cache.py                   # Thread-safe LRU + TTL query cache with hit-rate telemetry
│   ├── tracking.py                # Zero-dependency SQLite experiment run tracker
│   ├── retrieval/
│   │   ├── bm25.py                # Okapi BM25+ lexical retriever + metadata filters
│   │   ├── embeddings.py          # Pluggable embedders (Local SVD, OpenAI, Gemini, Ollama)
│   │   ├── vector.py              # L2-normalized cosine vector retriever
│   │   ├── reranker.py            # Cross-Signal local reranker + Cohere Rerank v3.5
│   │   ├── query_transform.py     # Local PRF expansion + LLM HyDE transformation
│   │   ├── context_packer.py      # Near-dup pruning, token budgets & Lost-in-the-Middle ordering
│   │   └── hybrid.py              # Weighted RRF fusion + 2-stage rerank pipeline
│   ├── generation/llm.py          # Grounded citation generation + smart abstention
│   ├── evaluation/
│   │   ├── metrics.py             # Hit@K, Recall@K, MRR, NDCG@K, Faithfulness, Citation Attribution, ROUGE-L
│   │   ├── judge.py               # Optional LLM-as-a-Judge evaluator
│   │   ├── synth.py               # Synthetic golden eval dataset generator
│   │   ├── report.py              # Standalone dark-mode HTML executive report generator
│   │   └── runner.py              # BenchmarkRunner, sweeps, baseline diff & CI quality gates
│   ├── api/                       # FastAPI REST + SSE streaming + telemetry + Pydantic v2 schemas
│   ├── ui/app.py                  # 6-tab Streamlit workbench
│   ├── cli.py                     # `rag-eval` Typer + Rich CLI
│   ├── pipeline.py                # Unified RAGPipeline orchestrator
│   ├── config.py                  # Pydantic Settings configuration
│   └── models.py                  # Typed domain models
├── tests/                         # 25 unit, API, CLI, advanced-feature & mocked-provider tests
├── .github/workflows/ci.yml       # GitHub Actions CI (Ruff + pytest + SDK smoke + Job Summary + HTML artifact + Gate)
├── CHANGELOG.md
├── CONTRIBUTING.md
├── Dockerfile
├── docker-compose.yml
└── Makefile
```

---

## Development & CI

```bash
make lint      # Ruff static analysis (src, tests, examples)
make test      # 25 tests with coverage report (84% overall, 90-100% on core modules)
make eval      # Full 4-strategy benchmark logged to SQLite
make report    # Export standalone dark-mode HTML executive report
make history   # View tracked SQLite experiment runs
make gate      # Enforce CI quality thresholds
make sweep     # Grid-search chunkers, chunk sizes, and fusion weights
make examples  # Smoke-test Python SDK examples
```

## License

MIT License — see [LICENSE](LICENSE) for details.
