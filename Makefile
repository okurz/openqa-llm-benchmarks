UV := $(shell command -v uv >/dev/null 2>&1 && echo 1)
ifeq ($(UV),1)
PYTHON ?= uv run --locked python
RUFF ?= uv run --locked ruff
else
$(warning uv not found; falling back to commands on PATH)
PYTHON ?= python3
RUFF ?= ruff
endif
SH_FILES := $(wildcard scripts/benchmarking/*.sh)

.PHONY: help
help: ## Show this help
	@grep -h -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-10s\033[0m %s\n", $$1, $$2}'

.DEFAULT_GOAL := help

.PHONY: check
check: test style ## Run tests and style checks

.PHONY: test
test: ## Run the pytest suite
	$(PYTHON) -m pytest tests

.PHONY: style
style: ## Check lint and formatting
	$(RUFF) check scripts tests
	$(RUFF) format --check scripts tests
	shellcheck $(SH_FILES)
	shfmt -d $(SH_FILES)

.PHONY: format
format: ## Apply formatting
	$(RUFF) format scripts tests
	shfmt -w $(SH_FILES)

.PHONY: coverage
coverage: ## Run the tests with a coverage report
	$(PYTHON) -m pytest tests --cov=scripts/benchmarking --cov-report=term-missing
