# Serving and containers

[Back to the project README](../README.md)

Run commands from the repository root. Use Python 3.12 and `make setup` for local
commands, and a running Docker engine for containers. Only trusted checkpoints
should be mounted: the shared checkpoint loader reconstructs the saved model,
including its installed Python head module, using CPU tensors and `weights_only=True`.
The default head is included in both images; a custom head requires installing
its package in the shared Docker build stage.

## Persistent inference API

```sh
.venv/bin/thermal-serve --checkpoint runs/phase2-smoke/best.pt
# Equivalent: .venv/bin/python -m thermal_presence.serve --checkpoint ...
```

This runs until interrupted, listening on `127.0.0.1:8080`. The checkpoint from
the [training smoke test](training.md#exact-60-frame-smoke-test-command) is an
example; any compatible trusted checkpoint works. `--host` and `--port` change
the listener, and `--threshold` sets a finite probability threshold in `[0,1]`
(default 0.5). Choose any nondefault threshold using validation data only, freeze
it before held-out assessment, and use the same value for evaluation and serving.

Each process loads the checkpoint once during startup through `load_checkpoint`,
reuses its `Preprocessing` object, and performs a warmup forward pass before
becoming ready. Missing, corrupt, incompatible, or nonfinite-output checkpoints
fail startup. There are no preprocessing overrides or training operations in the
request path. The model runs on CPU in eval/inference mode with one PyTorch thread;
Uvicorn uses one worker, and model forwards are serialized. Decoding and inference
run off the event loop so health requests can still be handled. Restart the process
to load a new checkpoint; changing the mounted file does not reload it.

- `GET /health`: HTTP 200 with `{"status":"ready","device":"cpu"}` after
  successful startup. An application without an initialized model returns 503;
  a startup failure exits the server rather than accepting requests.
- `POST /predict`: one raw PNG or JPEG body with `Content-Type: image/png` or
  `image/jpeg`. Multipart forms, JSON, and file paths are not accepted.
  HTTP 200 returns `probability` (`sigmoid(logit)`), integer `label` (0 or 1),
  and `threshold`. Equality at the threshold counts as label 1 (person present).
- Errors return JSON with `detail`: 400 for empty, malformed, truncated or
  animated images; 415 for unsupported or mismatched media types; 413 when
  the request exceeds 5 MiB or the decoded image exceeds 16 million pixels.
  `--max-request-bytes` and `--max-image-pixels` change these positive limits.
  Byte limits also apply to streamed bodies without `Content-Length`.
  Unexpected inference failures return HTTP 500 rather than invalid probabilities.

The default saved preprocessing converts to 8-bit grayscale, stretches using
bilinear interpolation, and scales float32 pixels to `[0,1]`. The resize dimensions
come from the checkpoint, including when they differ from training CLI defaults.
FastAPI exposes the API schema at `/openapi.json` and interactive docs at `/docs`.

With the server running, send a locally generated image (no dataset required):

```sh
mkdir -p runs/serving-smoke
.venv/bin/python -c "from PIL import Image; Image.new('L', (96, 64), 128).save('runs/serving-smoke/frame.png')"
curl --fail-with-body http://127.0.0.1:8080/health
curl --fail-with-body http://127.0.0.1:8080/predict \
  -H 'Content-Type: image/png' --data-binary @runs/serving-smoke/frame.png
```

The probability depends on the checkpoint. This is a transport/inference smoke
test, not a model-quality assessment. Stop the local server with Ctrl-C.

## Build the images

```sh
docker build --target training -t thermal-presence:training .
docker build --target sagemaker -t thermal-presence:sagemaker .
docker build --target serving -t thermal-presence:serving .
# Equivalent: make images
```

The single [Dockerfile](../Dockerfile) has shared `package` and `runtime` stages.
The `package` stage installs dependencies before copying and installing the application,
so source-only changes reuse the cached dependency installation. It uses Python 3.12
on Debian Bookworm, pinned Python dependencies
and the Linux CPU PyTorch wheel, and installs the same package into all targets.
Subsequent builds reuse cached shared stages. The base Python tag receives upstream
updates; these builds are not claimed to be bit-for-bit reproducible.

Local training and serving run as UID/GID `10001:10001`. Only the
[SageMaker training variant](aws-training.md) runs as root for managed mounts.
No image includes development dependencies, tests, an editable install, a
dataset, or a baked-in model. The allowlisted `.dockerignore`
keeps local data, run artifacts, `.venv`, Git files, and environment files out of
the build context. Build for the Docker engine's native architecture by default;
cross-platform deployment requires building and smoke-testing that platform too.

## Separate training and evaluation jobs

After the local LTDv2 retrieval described in the training guide:

```sh
mkdir -p runs
docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD/data/ltdv2,dst=/data,readonly" \
  --mount "type=bind,src=$PWD/runs,dst=/outputs" \
  thermal-presence:training thermal-train \
  --manifest /data/presence.csv --image-root /data \
  --epochs 3 --batch-size 8 --output-dir /outputs/container-train

docker run --rm --network none --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD/data/ltdv2,dst=/data,readonly" \
  --mount "type=bind,src=$PWD/runs,dst=/outputs" \
  thermal-presence:training thermal-evaluate \
  --checkpoint /outputs/container-train/best.pt \
  --manifest /data/presence.csv --image-root /data \
  --split test --threshold 0.5 --output-dir /outputs/container-evaluation
```

Both commands terminate after completing their batch job. Training writes
`run.json` and `best.pt`; evaluation separately writes `metrics.json`, checking
the original manifest and metadata hashes. Each output directory must be new.
The user override makes mounted output files writable by the current host user
on Linux; alternatively grant UID 10001 access to the output directory. Inputs
and checkpoints must be readable by the container user. Neither job starts an API.
Running the training target without a command displays training CLI help.

## Run the serving image and check health

```sh
docker run --detach --name thermal-presence-api --read-only \
  --publish 127.0.0.1:8080:8080 \
  --mount "type=bind,src=$PWD/runs/container-train,dst=/models,readonly" \
  thermal-presence:serving

docker logs thermal-presence-api
docker inspect --format '{{.State.Health.Status}}' thermal-presence-api
# Once healthy, run the curl smoke-test commands above.

docker stop --time 10 thermal-presence-api
docker rm thermal-presence-api
```

The default command listens on `0.0.0.0:8080` inside the container and loads
`/models/best.pt`. Only localhost is published on the host in this example.
Docker probes `/health` every 10 seconds (3-second timeout, 30-second startup grace,
three failed probes before unhealthy). For another checkpoint path or threshold,
append `thermal-serve --host 0.0.0.0 --checkpoint /models/other.pt --threshold 0.7`.
Keep the internal port at 8080 for the built-in health check; map a different host
port if needed. The exec-form command lets Uvicorn receive SIGTERM and shut down.
The read-only mount and container filesystem are sufficient for inference.

## Synthetic verification

```sh
make check
make container-smoke
# Reuse images already built without rebuilding:
.venv/bin/python -m tests.container_smoke
```

`make check` runs lint, formatting, types, and synthetic CPU tests without Docker
or network access. Serving tests verify checkpoint loading once per process
lifecycle, warmup/readiness, saved preprocessing and direct-model prediction
parity, threshold ties and overrides, eval/no-gradient behavior, unchanged weights
and checkpoint bytes, invalid startup and request handling, and byte/pixel limits.

`make container-smoke` builds all three images and runs
[tests/container_smoke.py](../tests/container_smoke.py). It checks the SageMaker
`train` command with a read-only input tree, no network or test images, and
reloads the managed model and run outputs. It separately creates six tiny images
and a group-disjoint manifest in a temporary directory, trains for one epoch in
the training image, evaluates that checkpoint in a separate container, and mounts
it read-only into the serving image. It checks both installed packages and CPU
wheels, default non-root users, missing-checkpoint startup failure, the actual
Docker health check, repeated HTTP predictions against the shared model loader,
invalid input recovery, artifact integrity, and graceful shutdown. It removes its
temporary data and serving container on completion; built images remain available.
It needs no real images, pretrained weights, or GPU. The host `.venv` is used for
fixtures and comparison; dependency/image downloads happen only during setup/build.

[GitHub Actions](../README.md#continuous-integration) runs the same smoke test.
The SageMaker hosting contract remains a later roadmap phase.
