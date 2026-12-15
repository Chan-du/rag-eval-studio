# 🔎 RAG Eval Studio

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39%2B-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**RAG Eval Studio** is a production-style **Hybrid Retrieval-Augmented Generation (RAG)** and **Automated RAG Evaluation** platform built with Python, FastAPI, and Streamlit.

It demonstrates end-to-end AI/LLM systems engineering: section-aware document chunking, hybrid lexical + semantic search via **Reciprocal Rank Fusion (RRF)**, grounded inline-citation generation across pluggable LLM providers (**Local zero-key mode**, **OpenAI**, **Google Gemini**, **Ollama**), and an automated evaluation harness measuring both **Information Retrieval** (`Recall@K`, `Precision@K`, `MRR`, `NDCG@K`) and **Generation Quality** (`Faithfulness`, `Answer Relevance`, `Citation Precision`).

---

## Architecture

```mermaid
flowchart LR
    A[Markdown / Text / JSON Docs] --> B[Section-Aware Chunker]
    B --> C1[BM25+ Lexical Index]
    B --> C2[Dense Vector Index\nTF-IDF + SVD / Custom Embeddings]
    Q[User Query] --> C1
    Q --> C2
    C1 --> D[Weighted Reciprocal Rank Fusion\nRRF]
    C2 --> D
    D --> E[Grounded LLM Provider\nLocal / OpenAI / Gemini / Ollama]
    E --> F[Grounded Answer + Inline Citations]
    D --> G[Automated Evaluation Harness\nRecall@K · MRR · NDCG@K · Faithfulness]
    F --> G
    F --> H[FastAPI REST API & Streamlit Dashboard]
```

---

## Key Features

- **Hybrid Retrieval with Reciprocal Rank Fusion (RRF)**: Combines a custom-implemented **Okapi BM25+** lexical index with an L2-normalized **Dense Vector** semantic index (`TF-IDF + TruncatedSVD` by default, or pluggable custom embedding functions) using configurable weighting (`alpha`) and RRF smoothing (`k`).
- **Section-Aware Document Chunking**: Splits Markdown/text/JSON documents on heading and sentence boundaries with configurable overlap, preserving document titles and section metadata.
- **Zero-API-Key Local Mode + Pluggable LLM Providers**: Runs 100% offline out of the box with a deterministic grounded extractive synthesizer (`LocalGroundedLLM`), and switches seamlessly to **OpenAI**, **Google Gemini**, or **Ollama** via environment variables.
- **Automated RAG Evaluation Harness**: Benchmarks `bm25`, `vector`, and `hybrid` strategies side-by-side against a curated 12-question AI/ML engineering golden dataset (`data/eval_dataset.json`).
- **FastAPI Backend + Interactive Streamlit Dashboard**: Includes OpenAPI-documented REST endpoints (`/health`, `/documents`, `/documents/ingest`, `/query`, `/evaluate`) and a 3-tab Streamlit workbench for live experimentation and visual benchmarking.
- **Production Engineering Polish**: Typed Pydantic v2 schemas, `pytest` unit & API integration tests, Ruff linting, Docker / Docker Compose, and GitHub Actions CI.

---

## Benchmark Results

Results on the bundled 6-document AI/ML engineering corpus (22 section-aware chunks) and 12 golden Q&A evaluation pairs (`python -m rag_eval_studio.evaluation.runner`):

| Strategy | Top-K | Recall@K | Precision@K | MRR | NDCG@K | Faithfulness | Answer Rel. | Citation Prec. | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bm25` | 4 | 1.000 | 0.521 | 1.000 | 1.000 | 1.000 | 0.451 | 1.000 | 0.08 |
| `vector` | 4 | 1.000 | 0.479 | 1.000 | 1.000 | 1.000 | 0.435 | 1.000 | 0.35 |
| `hybrid` | 4 | 1.000 | **0.528** | 1.000 | 1.000 | 1.000 | 0.448 | 1.000 | 0.35 |

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/Chan-du/rag-eval-studio.git
cd rag-eval-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run the Automated RAG Benchmark

```bash
python -m rag_eval_studio.evaluation.runner
```

### 3. Launch the Streamlit Dashboard

```bash
streamlit run src/rag_eval_studio/ui/app.py
```

### 4. Launch the FastAPI Service

```bash
uvicorn rag_eval_studio.api.main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for interactive Swagger/OpenAPI documentation.

#### Example API Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does Reciprocal Rank Fusion combine BM25 and dense vector search?",
    "strategy": "hybrid",
    "top_k": 4,
    "alpha": 0.5
  }'
```

### 5. Optional: Connect a Live LLM Provider

Copy `.env.example` to `.env` and set your preferred provider:

```bash
cp .env.example .env
# LLM_PROVIDER=openai  (with OPENAI_API_KEY)
# LLM_PROVIDER=gemini  (with GEMINI_API_KEY)
# LLM_PROVIDER=ollama  (with local Ollama running)
```

### 6. Run with Docker Compose

```bash
docker compose up --build
```

- FastAPI API: `http://localhost:8000/docs`
- Streamlit Dashboard: `http://localhost:8501`

---

## Project Structure

```text
rag-eval-studio/
├── data/
│   ├── corpus/                  # Curated AI/ML engineering Markdown knowledge base
│   └── eval_dataset.json        # 12 golden Q&A evaluation samples with ground-truth doc IDs
├── src/rag_eval_studio/
│   ├── ingestion/chunker.py     # Markdown section-aware overlapping chunker & loaders
│   ├── retrieval/
│   │   ├── bm25.py              # Okapi BM25+ lexical retriever
│   │   ├── vector.py            # Dense semantic vector retriever (TF-IDF+SVD / pluggable)
│   │   └── hybrid.py            # Weighted Reciprocal Rank Fusion (RRF) retriever
│   ├── generation/llm.py        # Grounded inline-citation generation (Local/OpenAI/Gemini/Ollama)
│   ├── evaluation/
│   │   ├── metrics.py           # Recall@K, Precision@K, MRR, NDCG@K, Faithfulness, Citation Prec.
│   │   └── runner.py            # Multi-strategy benchmark runner & Markdown report generator
│   ├── api/                     # FastAPI REST endpoints & Pydantic v2 schemas
│   ├── ui/app.py                # Interactive Streamlit playground & benchmark dashboard
│   ├── pipeline.py              # Unified RAGPipeline orchestrator
│   ├── config.py                # Pydantic Settings configuration
│   └── models.py                # Core domain models
├── tests/                       # Unit & FastAPI TestClient integration tests
├── .github/workflows/ci.yml     # GitHub Actions CI (Ruff + pytest + coverage + benchmark)
├── Dockerfile
├── docker-compose.yml
└── Makefile
```

---

## Running Tests & Linting

```bash
make lint   # Ruff static analysis
make test   # Pytest with coverage report
```

## License

MIT License — see [LICENSE](LICENSE) for details.
