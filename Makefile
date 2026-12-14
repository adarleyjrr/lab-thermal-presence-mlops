PYTHON := .venv/bin/python
RUFF := .venv/bin/ruff

.PHONY: setup check format images container-smoke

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

images:
	docker build $(TRAINING_BUILD_FLAGS) --target training -t thermal-presence:training .
	docker build --target sagemaker -t thermal-presence:sagemaker .
	docker build --target serving -t thermal-presence:serving .

container-smoke: images
	$(PYTHON) -m tests.container_smoke
