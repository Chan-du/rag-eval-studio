# Contributing to RAG Eval Studio

Contributions are welcome! Whether you are adding a new retriever, reranker, evaluation metric, document loader, or UI improvement, please follow these guidelines.

## Local Development Setup

```bash
git clone https://github.com/Chan-du/rag-eval-studio.git
cd rag-eval-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Verification Before Opening a PR

Run the full quality suite locally before pushing:

```bash
make lint    # Ruff static analysis across src, tests, examples
make test    # Pytest suite with coverage report
make gate    # Enforce RAG evaluation quality thresholds
```

## Adding New Components

- **Retrievers / Rerankers**: Implement `BaseEmbedder` or `BaseReranker` under `src/rag_eval_studio/retrieval/` and add unit tests with mocked HTTP responses (no live API keys required in CI).
- **Metrics**: Add pure functions in `src/rag_eval_studio/evaluation/metrics.py` with deterministic unit tests in `tests/test_evaluation.py`.
- **Document Loaders**: Extend `load_document_from_bytes` in `src/rag_eval_studio/ingestion/chunker.py` and register the extension in `SUPPORTED_EXTENSIONS`.
