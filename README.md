# Thermal Presence MLOps

A PyTorch-only MLOps lab for binary person presence detection in thermal frames: predict whether a frame contains a person. The first model will train on a small, reproducible LTDv2 subset.

The eventual workflow is **prepare data → train → evaluate → serve**. This initial scaffold contains documentation and placeholders only; no training or serving commands are implemented yet.

## Repository structure

```text
thermal-presence-mlops/
├── .gitignore
├── AGENTS.md
├── README.md
├── configs/
│   └── .gitkeep
├── src/
│   └── thermal_presence/
│       ├── __init__.py
│       ├── data.py
│       ├── evaluate.py
│       ├── model.py
│       ├── serve.py
│       └── train.py
└── tests/
    └── .gitkeep
```

## Project conventions

- Use PyTorch for model development and training.
- Split data by clip or date **before sampling** frames to prevent leakage between training, validation, and test sets.
- Make the LTDv2 subset reproducible by recording its selection criteria, sampling seed, and selected frame identifiers.
- Record the dataset revision and resolved configuration for each run.
- Use tiny synthetic fixtures for CPU CI; CI should not need downloaded datasets or model weights.
- Keep downloaded data, run outputs, and checkpoints out of Git.

## Roadmap

1. **Data preparation:** identify and record an LTDv2 revision, define binary presence labels, split by clip or date, and sample a small reproducible subset.
2. **Training:** add project packaging and configuration, then implement a PyTorch baseline with reproducible runs and checkpoint output.
3. **Evaluation:** report binary classification metrics on held-out data and record the evaluation configuration and dataset revision.
4. **Serving:** load a trained checkpoint and expose frame-level presence predictions.
5. **Docker:** package the implemented workflow in a reproducible container.
6. **GitHub Actions:** add CPU checks using tiny synthetic fixtures.

Project packaging (`pyproject.toml`), model implementation, weights, datasets, Docker files, and CI configuration are deferred beyond this first pass.

## Local development checks

The data builder and tests use only the Python standard library. Development tooling
uses a reusable, gitignored `.venv` with Ruff pinned in `requirements-dev.txt`:

```sh
make setup   # create .venv and install development tools
make format  # fix imports and other safe lint fixes, then format Python files
make check   # require clean lint, formatting, and all CPU tests
```

These commands use `.venv` directly; activation is optional. To use its interpreter
for other commands, run `source .venv/bin/activate`, or replace `python3` with
`.venv/bin/python`. Select `.venv/bin/python` in your editor as well.

`ruff.toml` is shared by the command line and Ruff-aware editors. It enables core
Python error checks, unused imports/variables, import sorting, and Bugbear checks;
Ruff also handles formatting.

Run `make check` before finishing each Python change, as required by `AGENTS.md`.
This is a local gate; CI and branch-protection enforcement remain future work.
