# Changelog

All notable changes to **RAG Eval Studio** are documented in this file.

## [0.3.0] - 2026-12-14
### Added
- **3 Chunking Strategies**: `fixed`, `section` (Markdown heading + sentence boundaries), and `semantic` (cosine similarity drop breakpoint detection).
- **Query Transformation (`QueryTransformer`)**: Local Pseudo-Relevance Feedback (`prf`) with out-of-domain noise guardrails + LLM-powered Hypothetical Document Embeddings (`hyde`).
- **Context Packing (`ContextPacker`)**: Near-duplicate chunk pruning, strict token-budget enforcement, and optional Lost-in-the-Middle reordering (Liu et al. 2023).
- **LRU + TTL Query Cache (`QueryCache`)**: Thread-safe caching with automatic invalidation on corpus mutations and hit-rate observability.
- **Sentence-Level Citation Attribution Metric**: Verifies each cited sentence against the specific chunk `[i]` it references to catch misattributed citations.
- **SQLite Experiment Tracker (`ExperimentTracker`)**: Logs benchmark runs with git SHA, strategy, chunker, hyperparameters, and metrics (`rag-eval history`, `GET /experiments`, Streamlit Trend Chart).
- **Standalone Dark-Mode HTML Executive Reports** (`rag-eval report`, `rag-eval benchmark --html`, downloadable in Streamlit and uploaded as CI artifacts).
- **FastAPI SSE Streaming & Batch APIs**: `POST /query/stream`, `POST /query/batch`, `GET /metrics`, and `GET /experiments`.
- **Expanded 10-Document Corpus & 28-Sample Hard Eval Set**: Added multi-hop, paraphrased vocabulary-mismatch, and unanswerable negative tests.
- **Runnable Python SDK Examples** (`examples/`) and comprehensive mocked-HTTP provider test coverage.

## [0.2.0] - 2026-12-14
### Added
- Installable `rag-eval` Typer + Rich CLI (`ingest`, `query`, `benchmark`, `gate`, `diff`, `sweep`, `generate-eval`).
- Multi-format document loaders (PDF, Markdown with YAML frontmatter, TXT, JSON, JSONL, CSV, source code) and safe JSON + NPZ disk persistence (`IndexStore`).
- Pluggable embedders (Local SVD, OpenAI, Gemini, Ollama), Stage-2 rerankers (`CrossSignalReranker`, `CohereReranker`), metadata filtering, and smart abstention.
- Optional LLM-as-a-Judge, synthetic golden dataset generator, hyperparameter sweep lab, and 5-tab Streamlit Studio.

## [0.1.0] - 2026-12-14
### Added
- Initial release with section-aware chunking, Okapi BM25+, dense vector search, weighted Reciprocal Rank Fusion (RRF), FastAPI service, Streamlit UI, and automated evaluation runner.
