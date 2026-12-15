.PHONY: setup test lint eval api ui clean

PYTHON := .venv/bin/python
PIP := .venv/bin/pip

setup:
	python3 -m venv .venv
	$(PIP) install -e ".[dev]"

test:
	$(PYTHON) -m pytest --cov=rag_eval_studio --cov-report=term-missing

lint:
	.venv/bin/ruff check src tests

eval:
	$(PYTHON) -m rag_eval_studio.evaluation.runner

api:
	.venv/bin/uvicorn rag_eval_studio.api.main:app --reload --port 8000

ui:
	.venv/bin/streamlit run src/rag_eval_studio/ui/app.py

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist src/*.egg-info
