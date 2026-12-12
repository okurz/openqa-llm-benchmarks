PYTHON ?= python3
RUFF ?= ruff
SH_FILES := $(wildcard scripts/benchmarking/*.sh)

.PHONY: all test style check

all: check

test:
	$(PYTHON) -m pytest tests

style:
	$(RUFF) check scripts tests
	$(RUFF) format --check scripts tests
	shellcheck $(SH_FILES)
	shfmt -d $(SH_FILES)

check: test style
