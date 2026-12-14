# Thermal Presence MLOps

A PyTorch MLOps project for binary person presence detection in thermal frames: predict whether a frame contains a person. It includes reproducible LTDv2 subset preparation, selective image retrieval, and CPU training and evaluation with run provenance and validation-selected checkpoints.

The workflow is **prepare data → train → evaluate → serve**. Data preparation, training, evaluation, and persistent CPU serving are implemented, with separate training/evaluation and serving container targets. The local 60-frame subset is for pipeline smoke testing, not a model-quality benchmark.

## Repository structure

```text
thermal-presence-mlops/
├── .github/workflows/ci.yml
├── .gitignore
├── .dockerignore
├── Dockerfile
├── AGENTS.md
├── README.md
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── Makefile
├── docs/
│   ├── aws-training.md
│   ├── evaluation.md
│   ├── serving.md
│   └── training.md
├── configs/
│   └── aws-training.yaml
├── src/
│   └── thermal_presence/
│       ├── __init__.py
│       ├── aws_job.py
│       ├── data.py
│       ├── dataset.py
│       ├── retrieve.py
│       ├── checkpoint.py
│       ├── evaluate.py
│       ├── model.py
│       ├── presence_head.py
│       ├── sagemaker.py
│       ├── serve.py
│       └── train.py
└── tests/
    ├── container_smoke.py
    ├── support.py
    ├── test_aws_training.py
    ├── test_data.py
    ├── test_dataset.py
    ├── test_evaluation.py
    ├── test_retrieve.py
    ├── test_serving.py
    ├── test_training.py
    └── test_training_pipeline.py
```

## Project conventions

- Use PyTorch for model development and training.
- Split data by clip or date **before sampling** frames to prevent leakage between training, validation, and test sets.
- Make the LTDv2 subset reproducible by recording its selection criteria, sampling seed, and selected frame identifiers.
- Record the dataset revision and resolved configuration for each run.
- Use tiny synthetic fixtures for CPU CI; CI should not need downloaded datasets or model weights.
- Keep downloaded data, run outputs, and checkpoints out of Git.

## Roadmap

1. **Data preparation — complete:** pinned LTDv2 revision, binary presence labels with explicit annotation-completeness handling, deterministic group-disjoint splits, provenance metadata, synthetic CPU tests, and a local 60-frame manifest. All 60 selected images have now been retrieved and verified.
2. **Training — implemented:** a two-stage CNN, presence classification head, binary cross-entropy training step, shared preprocessing, seeded CPU CLI, run metadata, validation selection, and checkpoint loading. Synthetic tests cover model contracts and training orchestration; the [training guide](docs/training.md) includes the real-data smoke-test command.
3. **Evaluation — implemented:** CPU CLI loads the best checkpoint with its saved preprocessing and reports held-out BCE loss, precision, recall, F1, and a labeled confusion matrix. Metrics include checkpoint, manifest, dataset revision, and evaluation configuration provenance. The threshold is fixed (default 0.5); any threshold tuning must use validation data only. Synthetic tests and the [evaluation guide](docs/evaluation.md) cover the evaluation contract and smoke test.
4. **Containerization and serving — implemented:** persistent FastAPI/Uvicorn CPU inference with prediction and readiness endpoints; one Dockerfile with shared package/runtime stages and `training` and `serving` targets. Training and evaluation remain separate batch commands. Both images install the same package and reuse model definitions, saved preprocessing, and checkpoint loading. Synthetic API tests and an end-to-end container smoke test cover the artifact handoff. See the [serving and containers guide](docs/serving.md).
5. **GitHub Actions — implemented:** [CI](#continuous-integration) runs synthetic CPU checks, builds the container images, and tests the checkpoint handoff.
6. **First AWS training job — implemented locally, live run pending:** the [AWS training guide](docs/aws-training.md) covers private ECR and S3, IAM, a single-instance SageMaker CPU job, CloudWatch logs, and artifact retrieval. The SageMaker image extends the training/evaluation target. Publishing and submission are manual, not CI actions.
7. **Automated ML pipeline:** use SageMaker Pipelines to connect training, evaluation through SageMaker Processing using the training/evaluation image, a quality gate, and model registration. Then deploy with the serving image and add monitoring. Use validation metrics for model selection and promotion decisions; reserve the test split for held-out assessment.

The images share code and build stages but run independently. Training and
evaluation are separate jobs that exchange artifacts and metrics; serving loads
the selected model for inference. Adapt the serving entry point and endpoints to
SageMaker's hosting contract when adding AWS deployment.

Verify the first managed run before starting Phase 7.

## Local development checks

Use **Python 3.12**. The manifest builder itself uses only the
standard library; image loading and training add Pillow, NumPy, and PyTorch;
serving adds FastAPI and Uvicorn.
Runtime and transitive dependencies are pinned in `requirements.txt`; development
tools are pinned in `requirements-dev.txt`. Linux selects the PyTorch CPU wheel;
macOS uses its standard wheel, with all training and evaluation explicitly on CPU. Setup installs
the package in editable mode into a reusable, gitignored `.venv`:

```sh
make setup   # create .venv, install pinned dependencies and the editable package
make format  # fix imports and other safe lint fixes, then format Python files
make check   # require clean lint, formatting, type checks, and all CPU tests
```

These commands use `.venv` directly; activation is optional. To use its interpreter
for other commands, run `source .venv/bin/activate`, or replace `python3` with
`.venv/bin/python`. Select `.venv/bin/python` in your editor as well.

`ruff.toml` is shared by the command line and Ruff-aware editors. It enables core
Python error checks, unused imports/variables, import sorting, and Bugbear checks;
Ruff also handles formatting.

`pyrightconfig.json` configures source discovery under `src/`, the local `.venv`,
and Basedpyright's basic type-checking mode. Manifest records have explicit field
types; raw JSON input and heterogeneous metadata remain dynamically typed and
are checked at runtime where used.

Run `make check` before finishing each Python change, as required by `AGENTS.md`.

## Continuous integration

The [CI workflow](.github/workflows/ci.yml) runs only on pull requests targeting
`main`. To reproduce it locally with Python 3.12 and Docker running:

```sh
make setup
make check
make container-smoke
```

The Ubuntu runner caches pip downloads using both requirements files.
`make container-smoke` depends on `make images`, so it builds all three targets before
testing the SageMaker file contract, local training, evaluation, and serving with a freshly
trained checkpoint. No real dataset, pretrained weights, GPU, or registry login
is required. Images stay on the runner and are not published.

CI imports and exports the training build's intermediate layers through the
GitHub Actions cache. The SageMaker and serving builds reuse the same Buildx builder and
shared runtime layers without a second cache upload.

## LTDv2 dataset

### Access and terms

Verified 2026-12-09 against the [official card at the pinned revision](https://huggingface.co/datasets/vapaau/LTDv2/blob/4431e6229f60e934843f2780b4829ec6939f3b9b/README.md) and the Hugging Face dataset API: public, `gated: false`. Anonymous metadata, range reads, and annotation download succeeded; no account, token, or acceptance step was required. No credentials were used. `data/ltdv2/` was tested writable and is covered by `/data/` in `.gitignore`.

LTDv2 is provided by Parola et al. under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which permits this project’s noncommercial use. Source: [LTDv2 dataset](https://huggingface.co/datasets/vapaau/LTDv2); citation: [Parola et al., 2025](https://doi.org/10.36227/techrxiv.175339329.95323969/v1). This project derives binary person-presence labels and custom splits from the original annotations. When sharing dataset material, retain attribution, the license link and supplied notices, and identify changes.

### Layout and annotation policy

Pinned revision: `4431e6229f60e934843f2780b4829ec6939f3b9b`.
The repository contains `data/Train.json` (1,007,584,332 bytes), `data/Valid.json` (133,998,185 bytes), `data/TestNoLabels.json` (33,284,258 bytes), and `data/frames.zip` (47,950,810,034 bytes). HTTP range reads work. Initial inspection used about 10 KB of annotation ranges, then downloaded only the 134 MB validation export; no images were downloaded. Full JSON is needed to reliably join image IDs to annotations, since they are separate arrays. A manifest can reference ZIP members without fetching image bytes; training will need those members extracted under the image root.

The export is COCO-style: `images`, `annotations`, `categories`, `info`, `licenses`. Image records include integer `id`, `file_name`, capture timestamp, size and weather metadata. Boxes contain `image_id`, `category_id`, `[x,y,width,height]`, `area`, `id`, and tracking `uid`. Categories are background=0, **person=1**, bicycle=2, motorcycle=3, vehicle=4. Paths look like `frames/20200514/clip_21_2239/image_0015.jpg`; a clip key must include its date.

The complete validation export has 43,850 images, 341,542 boxes, 176 dates, and 1,713 images with no person boxes. It contains **no zero-box images**. In COCO, an annotated empty image is an image record with no matching annotation rows, but this dataset has no explicit per-image completeness flag, and the public card does not explain empty-frame policy. Thus absence alone is not proof of a negative. The CLI defaults to excluding frames without proven person presence unless completeness is explicit. `--assume-complete` asserts that the supplied labeled export is exhaustive; this is an explicit, recorded assumption for the local validation-derived demonstration, not a verified guarantee about annotation quality. An optional image-level `fully_annotated` boolean overrides this assertion for synthetic or curated inputs. Missing annotation arrays and the official `Test-set` remain unknown even with this flag. Malformed/ignored boxes without a valid person box are ambiguous and excluded. A valid person box proves presence regardless of completeness.

Whole dates (default) or date/clip keys are assigned before sampling. Mixed-label groups are distributed first, then single-label groups fill missing label coverage and balance group counts across three splits (approximately equal group counts, not an official benchmark split). Each label must occur in at least three groups. Every output split must contain both labels, and no group may cross splits. Sampling selects up to `--per-label` frames per label per split without replacement. This balanced demonstration is not an estimate of natural prevalence. Internal splits made from `Valid.json` must not be presented as the official LTDv2 benchmark.

### Reproduce the local manifest

Run from the repository root with Python 3.9+; no third-party packages or GPU are needed:

```sh
mkdir -p data/ltdv2
curl -fL https://huggingface.co/datasets/vapaau/LTDv2/resolve/4431e6229f60e934843f2780b4829ec6939f3b9b/data/Valid.json -o data/ltdv2/Valid.json
PYTHONPATH=src python3 -m thermal_presence.data \
  --annotations data/ltdv2/Valid.json \
  --dataset-revision 4431e6229f60e934843f2780b4829ec6939f3b9b \
  --group-by date --seed 42 --per-label 10 --assume-complete \
  --output data/ltdv2/presence.csv
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_data.py' -v
```

`presence.csv` contains `frame_id,image_reference,group_id,split,label`. References are relative to the extraction root, and image existence is not verified. Treat frame IDs as strings when importing the CSV (the original IDs can exceed exact floating-point integer precision). `presence.json` records the source SHA-256, dataset revision, annotation completeness assertion, grouping/split rules, all eligible group assignments, selection criteria, seed, exclusion reasons and per-split label counts. The provided revision is provenance supplied by the caller; the CLI does not authenticate arbitrary local files against the Hub. For this download the source SHA-256 can be checked against the Hub's LFS object hash.

The local demonstration selects 60 frames: 10 negative and 10 positive in each of train, validation and test. Downloaded files and generated manifests remain under gitignored `data/`. Tests use only generated synthetic fixtures and cover empty/nonperson labels, missing/ambiguous annotations, completeness overrides, deterministic sampling and file output, group leakage, date/clip grouping, and insufficient label coverage.

## Training

All 60 manifest images were selectively retrieved from the pinned LTDv2 archive,
decoded, checked against their recorded 384×288 dimensions, and hashed. Verified
files are reused on reruns and remain under gitignored `data/`.

The training pipeline includes a manifest-backed PyTorch Dataset,
shared grayscale preprocessing, a seeded CPU CLI, run provenance, and
checkpoints selected by validation loss. Existing split assignments are preserved;
training uses 20 train and 20 validation frames and leaves the test split untouched.

The [backbone](src/thermal_presence/model.py) uses two convolution–SiLU–max-pooling
stages. The [presence head](src/thermal_presence/presence_head.py) pools spatial
features and returns one raw logit per image. The [training step](src/thermal_presence/train.py)
uses `BCEWithLogitsLoss` and one optimizer update per batch. `make check` includes
the backbone, optimizer-step, and checkpoint contract tests.

See the **[training guide](docs/training.md)** for the architecture diagram,
interfaces, retrieval details, resolution choices, tests, and exact smoke-test
command. Each run writes configuration and metrics to `run.json` and the best
validation checkpoint to `best.pt` in a new output directory.

## Evaluation

The CPU evaluator reuses `load_checkpoint` and its saved preprocessing, opens only
the requested `test` (default) or `validation` split, and computes sample-mean BCE,
positive-class precision, recall, F1, and a confusion matrix. It verifies the
manifest and metadata hashes against the training checkpoint to preserve the
original split assignments. A new output directory receives `metrics.json` with
resolved configuration and artifact provenance.

See the **[evaluation guide](docs/evaluation.md)** for the smoke-test command,
metric definitions, and validation-only threshold policy. The CLI performs no
threshold search; freeze any validation-chosen threshold before assessing test.

## Containerization and serving

`thermal-serve` loads a trusted checkpoint once at startup, warms up the model,
and exposes `GET /health` and `POST /predict` on port 8080. Predictions accept
raw PNG/JPEG bytes and return a presence probability, binary label, and fixed
threshold. Inference uses the saved preprocessing, CPU eval mode, and no gradients.

```sh
make images           # build training, sagemaker, and serving targets
make container-smoke  # build and exercise all three with synthetic CPU fixtures
```

Docker must be running. The image builds download dependencies; smoke tests need
no real data, GPU, or pretrained weights. `make check` remains Docker-independent.
See the **[serving and containers guide](docs/serving.md)** for local API usage,
separate container training/evaluation commands, checkpoint mounts, curl requests,
health checks, and smoke-test details.
