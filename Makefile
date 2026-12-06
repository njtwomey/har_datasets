# Developer tasks. Everything runs inside the uv-managed environment.
.DEFAULT_GOAL := help
UV ?= uv
SRC := src tests scripts examples docs/api conftest.py
# the coverage the fast tests must keep (CI fails below it); raise it as tests are added
COVERAGE_FLOOR ?= 93
# mkdocs plugins print notices about MkDocs 2 on every build; the site pins MkDocs 1
export NO_MKDOCS_2_WARNING := 1
export DISABLE_MKDOCS_2_WARNING := true

.PHONY: help install format lint typecheck test test-fast test-examples coverage test-network test-notebooks docs \
	docs-check site site-serve check prepare bench-smoke bench report notebooks build version clean clean-cache \
	clean-raw clean-all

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

test-examples: ## Run every script in examples/ on small synthetic data
	$(UV) run pytest tests/examples -m slow -p no:cacheprovider

coverage: ## Fast tests with coverage; fails below COVERAGE_FLOOR percent
	$(UV) run pytest -m "not slow" -p no:cacheprovider --cov=har_datasets --cov-report=term-missing:skip-covered \
		--cov-fail-under=$(COVERAGE_FLOOR)

test-network: ## Also download and build every real dataset (slow, large)
	HAR_TEST_NETWORK=1 $(UV) run pytest -m network

test-notebooks: ## Run every notebook without saving it (~40 min warm; NB=<pattern> picks some)
	HAR_TEST_NOTEBOOKS=1 $(UV) run --group notebooks pytest tests/test_notebooks.py -m notebooks -rP \
		-p no:cacheprovider $(if $(NB),-k "$(NB)")

docs: ## Regenerate docs/ and the README dataset table
	$(UV) run scripts/build_docs.py

docs-check: ## Fail if generated docs are stale
	$(UV) run scripts/build_docs.py --check

site: ## Build the documentation site into build/site (any warning fails)
	$(UV) run --group docs mkdocs build --strict

site-serve: ## Serve the documentation site at http://127.0.0.1:8000, rebuilding on changes
	$(UV) run --group docs mkdocs serve

check: lint typecheck test-fast docs-check site ## What CI checks (CI adds other Pythons, macOS and lowest versions)

prepare: ## Download and convert all datasets, carrying on past failures
	$(UV) run har prepare --keep-going

bench-smoke: ## Tiny benchmark to check the pipeline end to end
	$(UV) run har bench run --suite smoke

bench: ## The standard benchmark suite (long; SUITE=<name> for another, see har bench list)
	$(UV) run har bench run --suite $(or $(SUITE),standard)

report: ## Summarise benchmark results into docs/benchmarks.md
	$(UV) run har bench report --markdown docs/benchmarks.md

notebooks: ## Rebuild the notebooks from notebooks/src and run them, saving outputs (NB=<name> for some)
	$(UV) run --group notebooks scripts/build_notebooks.py --execute $(NB)

build: ## Build the sdist and wheel into dist/
	$(UV) build

version: ## Set the package version: make version V=0.2.0 (pyproject.toml, uv.lock, CITATION.cff)
	@test -n "$(V)" || { echo "usage: make version V=x.y.z"; exit 1; }
	$(UV) version $(V)
	perl -pi -e 's/^version: .*/version: "$(V)"/' CITATION.cff

clean: ## Remove build and tool artefacts, including the built site (never data)
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

clean-cache: ## Delete the flow, feature and model cache under the data home
	$(UV) run har clean --cache

clean-raw: ## Delete downloads and extracted files under the data home (prepared datasets stay usable)
	$(UV) run har clean --raw

clean-all: clean clean-cache clean-raw ## clean + clean-cache + clean-raw; keeps prepared datasets and results
