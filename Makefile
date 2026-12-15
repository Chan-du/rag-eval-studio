.PHONY: setup test lint eval report gate sweep history api ui examples clean

PYTHON := .venv/bin/python
PIP := .venv/bin/pip
CLI := .venv/bin/rag-eval

setup:
	python3 -m venv .venv
	$(PIP) install -e ".[dev]"

test:
	$(PYTHON) -m pytest --cov=rag_eval_studio --cov-report=term-missing

lint:
	.venv/bin/ruff check src tests examples

eval:
	$(CLI) benchmark --top-k 4 --track

report:
	$(CLI) report --output reports/benchmark_report.html

history:
	$(CLI) history --limit 20

gate:
	$(CLI) gate --strategy hybrid_rerank --min-recall 0.90 --min-mrr 0.90 --min-faithfulness 0.90 --min-abstention 0.90

sweep:
	$(CLI) sweep --chunking-strategies fixed,section,semantic --chunk-sizes 350,450 --alphas 0.25,0.5,0.75 --top-ks 4

examples:
	$(PYTHON) examples/quickstart_python_sdk.py
	$(PYTHON) examples/custom_corpus_ci_gate.py

api:
	.venv/bin/uvicorn rag_eval_studio.api.main:app --reload --port 8000

ui:
	.venv/bin/streamlit run src/rag_eval_studio/ui/app.py

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist src/*.egg-info .rag_index .rag_eval_runs.db reports/*.html reports/*.json reports/*.md
