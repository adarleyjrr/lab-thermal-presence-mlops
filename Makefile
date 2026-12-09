PYTHON := .venv/bin/python
RUFF := .venv/bin/ruff

.PHONY: setup check format

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements-dev.txt

check:
	$(RUFF) check .
	$(RUFF) format --check .
	.venv/bin/basedpyright
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

format:
	$(RUFF) check --fix .
	$(RUFF) format .
