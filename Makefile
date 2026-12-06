# Developer tasks. Everything runs inside the uv-managed environment.
.DEFAULT_GOAL := help
UV ?= uv
SRC := src tests scripts

.PHONY: help install format lint typecheck test test-fast test-network test-notebooks docs docs-check check prepare bench-smoke bench report notebooks clean

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*##/ {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Create the environment with all extras and dev tools
	$(UV) sync --all-extras

format: ## Auto-format and apply safe lint fixes
	$(UV) run ruff format $(SRC)
	$(UV) run ruff check --fix $(SRC)

lint: ## Lint and check formatting
	$(UV) run ruff check $(SRC)
	$(UV) run ruff format --check $(SRC)

typecheck: ## Strict static type checking
	$(UV) run mypy

test: ## Full test suite (incl. doctests and deep-learning tests)
	$(UV) run pytest

test-fast: ## Tests without the slow deep-learning ones
	$(UV) run pytest -m "not slow"

test-network: ## Also download and build every real dataset (slow, large)
	HAR_TEST_NETWORK=1 $(UV) run pytest -m network

test-notebooks: ## Run every notebook without saving it (~40 min warm; NB=<pattern> picks some)
	HAR_TEST_NOTEBOOKS=1 $(UV) run --group notebooks pytest tests/test_notebooks.py -m notebooks -rP \
		-p no:cacheprovider $(if $(NB),-k "$(NB)")

docs: ## Regenerate docs/ and the README dataset table
	$(UV) run scripts/build_docs.py

docs-check: ## Fail if generated docs are stale
	$(UV) run scripts/build_docs.py --check

check: lint typecheck test-fast docs-check ## Everything CI runs

prepare: ## Download and convert all datasets
	$(UV) run scripts/prepare_datasets.py

bench-smoke: ## Tiny benchmark to check the pipeline end to end
	$(UV) run python -m benchmark run --suite smoke

bench: ## The standard benchmark suite (long)
	$(UV) run python -m benchmark run --suite standard

report: ## Summarise benchmark results
	$(UV) run python -m benchmark report --markdown docs/benchmarks.md

notebooks: ## Run the tutorial notebooks and save their outputs in place
	$(UV) run --group notebooks jupyter nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.record_timing=False notebooks/*.ipynb

clean: ## Remove caches and build artefacts (not downloaded data)
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
