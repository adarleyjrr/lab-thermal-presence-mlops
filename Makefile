PYTHON := .venv/bin/python
RUFF := .venv/bin/ruff

.PHONY: setup check format exercise

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install --no-build-isolation --no-deps -e .

check:
	$(RUFF) check .
	$(RUFF) format --check .
	.venv/bin/basedpyright
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

format:
	$(RUFF) check --fix .
	$(RUFF) format .

exercise:
	$(PYTHON) -m unittest discover -s exercises -p 'test_*.py' -v
