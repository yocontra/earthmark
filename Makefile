PYTHON ?= .venv/bin/python
RUFF ?= .venv/bin/ruff
TY ?= .venv/bin/ty
PYTEST ?= .venv/bin/pytest
EARTHMARK ?= .venv/bin/earthmark

PYTHONPATH := src$(if $(PYTHONPATH),:$(PYTHONPATH))
export PYTHONPATH

.PHONY: lint fmt type check test planted-bench

lint:
	$(RUFF) check src tests

fmt:
	$(RUFF) format src tests

type:
	$(TY) check

check: lint type
	$(RUFF) format --check src tests

test:
	$(PYTEST) -q

planted-bench:
	$(EARTHMARK) planted-bench
