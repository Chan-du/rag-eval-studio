# 🔎 RAG Eval Studio

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39%2B-FF4B4B.svg)](https://streamlit.io/)
[![Typer CLI](https://img.shields.io/badge/CLI-rag--eval-purple.svg)](#cli-reference-rag-eval)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**RAG Eval Studio** is a practical, drop-in **Hybrid RAG & Automated Evaluation Toolkit** (CLI + FastAPI Service + 5-Tab Streamlit Workbench) designed for AI/ML engineers who want to **build, tune, benchmark, and regression-test** Retrieval-Augmented Generation pipelines without guesswork.

Point it at **any folder of PDFs, Markdown, TXT, JSON/JSONL, CSV, or source code**, run 100% offline with zero API keys (or plug in **OpenAI**, **Google Gemini**, **Ollama**, and **Cohere Rerank**), and catch retrieval or hallucination regressions right in CI/CD.

---

## Why Use RAG Eval Studio?

| Real-World RAG Pain Point | How RAG Eval Studio Solves It |
| :--- | :--- |
| **"Should we use BM25, dense vectors, hybrid RRF, or a reranker?"** | Benchmark all 4 strategies (`bm25`, `vector`, `hybrid`, `hybrid_rerank`) side-by-side with `rag-eval benchmark` or live A/B diff in the UI. |
| **"What `chunk_size`, `alpha`, and `top_k` work best for our docs?"** | Run `rag-eval sweep` to grid-search chunking and fusion parameters and rank winners on a Quality-vs-Latency Pareto frontier. |
| **"How do we stop prompt/chunking tweaks from breaking production RAG?"** | Add `rag-eval gate` and `rag-eval diff baseline.json latest.json` directly into GitHub Actions CI to fail PRs on metric drops. |
| **"We don't have a golden Q&A eval dataset yet."** | Run `rag-eval generate-eval --corpus ./your-docs` to bootstrap a golden evaluation JSON (including unanswerable hallucination tests). |
| **"Our RAG hallucinates when asked out-of-domain questions."** | Built-in abstention detection, negative unanswerable evaluation samples, and automated failure-mode diagnosis (`retrieval_miss`, `partial_recall`, `low_faithfulness`, `hallucinated_unanswerable`). |

---

## Architecture

```mermaid
flowchart LR
    A[PDF · MD · TXT · JSONL · CSV · Code] --> B[Section-Aware Chunker\n+ Frontmatter Metadata]
    B --> S[(Disk Index Store\nJSON + Compressed NPZ)]
    B --> C1[BM25+ Lexical Index\n+ Metadata Filtering]
    B --> C2[Dense Vector Index\nLocal SVD / OpenAI / Gemini / Ollama]
    Q[User Query + Filters] --> C1
    Q --> C2
    C1 --> D[Weighted Reciprocal Rank Fusion\nRRF]
    C2 --> D
    D --> R[Stage-2 Reranker\nCross-Signal / Cohere Rerank]
    R --> E[Grounded LLM Provider\nLocal / OpenAI / Gemini / Ollama]
    E --> F[Grounded Answer + Citations\n+ Abstention Detection]
    R --> G[Evaluation & Optimization Suite\nIR Metrics · ROUGE-L · LLM-as-a-Judge\nSweeps · Regression Diff · CI Gates]
    F --> G
    F --> H[CLI · FastAPI REST · Streamlit 5-Tab Studio]
```

---

## Key Capabilities

- **Multi-Format Ingestion & Safe Disk Persistence**: Ingest `.pdf`, `.md` (with YAML frontmatter), `.txt`, `.json`, `.jsonl`, `.csv`, `.py`, `.sql`, `.ts`, `.js`, and `.yaml` recursively, then save/reload indices safely via JSON + compressed NumPy `.npz` (`IndexStore`, zero pickle).
- **4 Retrieval Architectures + Metadata Filtering**:
  - `bm25`: Custom Okapi BM25+ lexical retriever.
  - `vector`: L2-normalized dense embeddings (`LocalTFIDFSVDEmbedder`, `OpenAIEmbedder`, `GeminiEmbedder`, `OllamaEmbedder`).
  - `hybrid`: Weighted Reciprocal Rank Fusion (`alpha`, `rrf_k`).
  - `hybrid_rerank`: Two-stage retrieval with `CrossSignalReranker` (term coverage + bigram proximity + heading alignment + RRF prior) or live **Cohere Rerank v3.5**.
- **Grounded Generation + Smart Abstention**: Enforces inline citations `[1]`, `[2]` and abstains when retrieved context lacks evidence—measured explicitly via `abstention_accuracy`.
- **Comprehensive Evaluation Engine**:
  - **IR Metrics**: `Hit@K`, `Recall@K`, `Precision@K`, `MRR`, `NDCG@K`.
  - **Generation Metrics**: Sentence-level `Faithfulness`, `Answer Relevance`, `ROUGE-L`, `Citation Precision`, `Abstention Accuracy`, and **optional LLM-as-a-Judge**.
  - **Production MLOps Tools**: Automated failure-mode diagnosis, baseline regression diffing (`rag-eval diff`), CI quality gates (`rag-eval gate`), hyperparameter grid search (`rag-eval sweep`), and synthetic golden dataset generation (`rag-eval generate-eval`).

---

## Benchmark Results

Results on the bundled 8-document AI/ML engineering corpus (including multi-hop synthesis and unanswerable negative tests across 20 golden Q&A samples via `rag-eval benchmark --top-k 4`):

| Strategy | Top-K | Hit@K | Recall@K | Precision@K | MRR | NDCG@K | Faithfulness | ROUGE-L | Abstention | Avg / P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 4 | 1.000 | 1.000 | 0.542 | 1.000 | 1.000 | 1.000 | 0.282 | 1.000 | 0.12 / 0.15 |
| `vector` | 4 | 1.000 | 1.000 | 0.509 | 0.972 | 0.980 | 1.000 | 0.289 | 1.000 | 0.37 / 0.43 |
| `hybrid` | 4 | 1.000 | 1.000 | 0.523 | 1.000 | 1.000 | 1.000 | 0.282 | 1.000 | 0.41 / 0.44 |
| `hybrid_rerank` | 4 | 1.000 | 1.000 | **0.565** | 1.000 | 1.000 | 1.000 | 0.286 | 1.000 | 0.65 / 0.72 |

Two-stage `hybrid_rerank` achieves the highest `Precision@4` (**0.565**) while maintaining perfect Recall, MRR, NDCG, Faithfulness, and Abstention Accuracy at **< 1 ms** P95 latency in local mode.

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
# 1. Ingest any directory of PDFs/Markdown/JSONL/CSV/Code & persist to .rag_index/
rag-eval ingest ./data/corpus --index-dir .rag_index --chunk-size 450

# 2. Query with 2-stage Hybrid + Reranker and metadata filtering
rag-eval query "How do KV caching and PagedAttention optimize LLM memory?" \
  --strategy hybrid_rerank --top-k 4 --filter category=inference

# 3. Benchmark all 4 retrieval strategies & export JSON + Markdown reports
rag-eval benchmark --top-k 4 --output reports/baseline.json --markdown reports/baseline.md

# 4. Enforce a CI/CD quality gate (exits 1 if any metric regresses below threshold)
rag-eval gate --strategy hybrid_rerank \
  --min-recall 0.90 --min-mrr 0.90 --min-faithfulness 0.90 --min-abstention 0.90

# 5. Diff a candidate benchmark against a saved baseline
rag-eval diff reports/baseline.json reports/candidate.json --tolerance 0.02

# 6. Auto-tune chunk_size, hybrid alpha, and top_k via grid search
rag-eval sweep --chunk-sizes 300,450,650 --alphas 0.25,0.5,0.75 --top-ks 3,5

# 7. Bootstrap a golden evaluation dataset from your own documents
rag-eval generate-eval --corpus ./my_docs --output my_eval_dataset.json --max-samples 15
```

### 3. Launch the 5-Tab Streamlit Studio

```bash
streamlit run src/rag_eval_studio/ui/app.py
```

Includes:
1. **💬 Playground & A/B Diff** — Query with metadata filters or compare any two strategies side-by-side.
2. **📊 Evaluation & Regressions** — Run 4-strategy benchmarks, pin baselines, inspect failure modes, and export reports.
3. **🧪 Hyperparameter Sweep** — Interactive grid search with Quality-vs-Latency Pareto scatter plots.
4. **✨ Synthetic Eval Generator** — One-click golden Q&A generation & JSON download.
5. **📚 Knowledge Base Manager** — Upload PDFs/Markdown/CSV/JSONL, delete docs, and save/reload `.rag_index/`.

### 4. Launch the FastAPI REST Service

```bash
uvicorn rag_eval_studio.api.main:app --reload --port 8000
```

Interactive Swagger docs are live at `http://localhost:8000/docs`.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Index counts + active LLM, embedding, and reranker telemetry |
| `GET` | `/documents` | List indexed documents, metadata, and chunk counts |
| `POST` | `/documents/ingest` | Upsert a structured JSON document into the live index |
| `POST` | `/documents/upload` | Multipart file upload (`.pdf`, `.md`, `.txt`, `.json`, `.jsonl`, `.csv`, code) |
| `DELETE` | `/documents/{doc_id}` | Delete a document and rebuild indices |
| `POST` | `/index/save` & `/index/load` | Persist or restore `.rag_index/` on disk |
| `POST` | `/query` | Run RAG with `strategy`, `top_k`, `alpha`, `rrf_k`, and metadata `filters` |
| `POST` | `/evaluate` | Run multi-strategy benchmark (+ optional `use_llm_judge`) |
| `POST` | `/sweep` | Execute hyperparameter grid search and return ranked configs |
| `POST` | `/eval-dataset/generate` | Generate a starter golden eval dataset from the live index |

### 5. Connect Live LLM, Embedding, or Reranker APIs (Optional)

Copy `.env.example` to `.env` and enable any combination of providers:

```bash
cp .env.example .env
# LLM_PROVIDER=openai | gemini | ollama | local
# EMBEDDING_PROVIDER=openai | gemini | ollama | local
# COHERE_API_KEY=...  # automatically upgrades Stage-2 reranker to Cohere Rerank v3.5
```

### 6. Run with Docker Compose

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
│   ├── corpus/                   # 8 AI/ML engineering guides with YAML frontmatter metadata
│   └── eval_dataset.json         # 20 golden Q&A pairs (single-hop, multi-hop, & unanswerable)
├── src/rag_eval_studio/
│   ├── ingestion/chunker.py      # PDF/MD/TXT/JSON/JSONL/CSV/code loaders + section chunker
│   ├── storage.py                # Safe JSON + compressed NPZ disk index persistence
│   ├── retrieval/
│   │   ├── bm25.py               # Okapi BM25+ lexical retriever + metadata filters
│   │   ├── embeddings.py         # Pluggable embedders (Local SVD, OpenAI, Gemini, Ollama)
│   │   ├── vector.py             # L2-normalized cosine vector retriever
│   │   ├── reranker.py           # Cross-Signal local reranker + Cohere Rerank API
│   │   └── hybrid.py             # Weighted RRF fusion + 2-stage rerank pipeline
│   ├── generation/llm.py         # Grounded citation generation + smart abstention
│   ├── evaluation/
│   │   ├── metrics.py            # Hit@K, Recall@K, MRR, NDCG@K, Faithfulness, ROUGE-L, Failure Diagnosis
│   │   ├── judge.py              # Optional LLM-as-a-Judge evaluator
│   │   ├── synth.py              # Synthetic golden eval dataset generator
│   │   └── runner.py             # BenchmarkRunner, sweeps, baseline diff, & CI quality gates
│   ├── api/                      # FastAPI service + timing middleware + Pydantic v2 schemas
│   ├── ui/app.py                 # 5-tab Streamlit workbench
│   ├── cli.py                    # `rag-eval` Typer + Rich CLI
│   ├── pipeline.py               # Unified RAGPipeline orchestrator
│   ├── config.py                 # Pydantic Settings configuration
│   └── models.py                 # Core typed domain models
├── tests/                        # Unit, API integration, and CLI test suites
├── .github/workflows/ci.yml      # GitHub Actions CI (Ruff + pytest + rag-eval quality gate)
├── Dockerfile
├── docker-compose.yml
└── Makefile
```

---

## Development & CI

```bash
make lint   # Ruff static analysis
make test   # Pytest with coverage report
make eval   # Full 4-strategy benchmark table
make gate   # Enforce CI quality gate thresholds
make sweep  # Run hyperparameter grid search
```

## License

MIT License — see [LICENSE](LICENSE) for details.
