# Phase 2: hands-on training exercise

[Back to the project README](../README.md)

The retrieval and CPU training scaffold are ready. Your remaining work is to
implement the CNN backbone and one training step, then supply your existing
`PresenceHead`. This guide covers the interfaces, verification, and smoke test.

Run every command below from the **repository root**, including commands for tests
in this folder. Use Python 3.12 and run `make setup` first if the local environment
is not already installed.

## Retrieve the manifest images

The original `presence.csv` and `presence.json` are unchanged. The Phase 1 metadata's
`images_downloaded_or_verified: false` describes the manifest-building operation;
the separate `retrieval.json` is the current image-verification record. The manifest
SHA-256 is `c01353d324e093c6d82a7e6a11ac6aa219c2370c85c21a6a2b2644f24e171f99`.

From the repository root, inspect and estimate before retrieving:

```sh
.venv/bin/python -m thermal_presence.retrieve \
  --manifest data/ltdv2/presence.csv \
  --annotations data/ltdv2/Valid.json \
  --image-root data/ltdv2 --inspect-only

.venv/bin/python -m thermal_presence.retrieve \
  --manifest data/ltdv2/presence.csv \
  --annotations data/ltdv2/Valid.json \
  --image-root data/ltdv2
```

Verified on 2026-12-09: the pinned 47,950,810,034-byte ZIP has 1,078,377 directory
entries and all 60 manifest paths match exactly. Directory inspection transferred
141,977,351 bytes, cached under `data/ltdv2/.zip-directory/`. Before fetching images,
the selected compressed payload estimate was 2,709,635 bytes; the conservative
bound including variable local headers was 6,646,099 bytes. Actual image range
transfer was **2,715,919 bytes**, yielding 2,712,820 bytes of extracted JPEGs.
Only selected image payloads were fetched. All 60 decoded as grayscale `L`,
**384×288**, matching every selected annotation's width and height.

`retrieval-plan.json` records the directory match and estimate. `retrieval.json`
records per-file SHA-256, size, mode, actual/expected dimensions, revision, and
manifest hash. Reruns rehash and decode files before reusing them; corrupt/missing
files are fetched again. The directory cache is also checksummed. A verified
rerun reused all 60 files and transferred zero directory or image bytes. Source
annotations must match the manifest's recorded source hash. Transport requires
an exact HTTP 206 range response and refuses full-archive responses. Unsupported
ZIP methods or excessive ranges fail explicitly; synthetic tests remain available
if retrieval is unavailable. No full archive is downloaded.

## Your two implementations and head integration

1. **[src/thermal_presence/model.py](../src/thermal_presence/model.py) → `build_backbone(channels)`**:
   return an `nn.Module` that maps `[B,1,H,W]` to one `[B,channels,H',W']`
   feature map. Register layers when building it. Keep spatial dimensions positive;
   do not add a classifier or sigmoid. The docstring is the complete interface.
2. **[src/thermal_presence/train.py](../src/thermal_presence/train.py) → `train_step(model, batch, optimizer)`**:
   enter training mode, clear gradients, compute raw `[B,1]` logits and mean
   `BCEWithLogitsLoss` against matching float `[B,1]` targets, backpropagate,
   update the optimizer once, and return a detached Python `float` loss.

Supply your existing head as `src/thermal_presence/presence_head.py` exporting
`PresenceHead`, or pass `--head your_package.module:PresenceHead` after installing
that package in `.venv`. The wrapper constructs **`PresenceHead(nc=1, ch=C)`** and
passes the single feature tensor directly. The head must return **raw `[B,1]`
logits in both training and eval modes**. If your other repo's head returns a
list/tuple, takes a feature list, or applies sigmoid in eval, adapt its interface
when bringing it over. The fixture head in [tests/support.py](../tests/support.py) is only for tests;
the CLI defaults to your supplied head and has no silent substitute.

[src/thermal_presence/dataset.py](../src/thermal_presence/dataset.py) preserves the manifest's existing split
assignments and order. It converts each image with Pillow `convert("L")` (8-bit
luminance), stretches to width 96 × height 64 with bilinear interpolation, and
scales to float32 `[0,1]` by dividing by 255. There is no augmentation or additional
normalization. Training and validation share the identical `Preprocessing`
settings. Dataset items are `(image[1,H,W], target[1])`; batching yields
`[B,1,H,W]` and `[B,1]`. `--height` and `--width` change the recorded resize size.

## Backbone recipe for this exercise

Use two stages of **convolution → SiLU → max pooling**. This is a conventional
small CNN pattern; no web search or architecture design is needed to start this
exercise. Arbitrary combinations are not guaranteed to work: the channels must
connect, spatial dimensions must stay positive, and the output must match the
head's interface. This recipe provides a baseline for practicing PyTorch and
checking the training pipeline, not a guarantee of good presence predictions.
The 60-frame smoke test is too small to establish model quality.

Build the following sequence inside `build_backbone(channels)` using
`nn.Sequential`. Here `B` is batch size and `C` is the requested `channels` value
(16 by default). Shapes below use the default height 64 × width 96.

```mermaid
flowchart TD
    image["Grayscale input: [B, 1, 64, 96]"]
    subgraph backbone["Backbone: nn.Sequential"]
        conv1["nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1)<br/>[B, 8, 64, 96]"]
        act1["nn.SiLU()<br/>[B, 8, 64, 96]"]
        pool1["nn.MaxPool2d(kernel_size=2, stride=2)<br/>[B, 8, 32, 48]"]
        conv2["nn.Conv2d(8, C, kernel_size=3, stride=1, padding=1)<br/>[B, C, 32, 48]"]
        act2["nn.SiLU()<br/>[B, C, 32, 48]"]
        pool2["nn.MaxPool2d(kernel_size=2, stride=2)<br/>[B, C, 16, 24]"]
        conv1 --> act1 --> pool1 --> conv2 --> act2 --> pool2
    end
    image --> conv1
    pool2 --> head["Existing PresenceHead(nc=1, ch=C)<br/>Raw logits: [B, 1]"]
    head --> loss["BCEWithLogitsLoss + targets [B, 1]<br/>Scalar training loss"]
```

- **Conv2d** learns filters and biases. These 3×3 convolutions preserve height
  and width because stride is 1 and padding is 1; they change the channel count.
- **SiLU** adds nonlinearity without changing shape. It has no learnable
  parameters, but gradients pass through it to the convolution.
- **MaxPool2d** halves height and width for these even-sized inputs. It has no
  learnable parameters and leaves the channel count unchanged.

Return the backbone only; `PresenceModel` attaches your head. Keep flattening,
classification, and a final sigmoid out of the backbone. The head returns logits;
`BCEWithLogitsLoss` handles sigmoid internally during training.

Your Python task is to construct and connect these six modules. Check shapes
first: a 32×48 input should produce `[B, C, 8, 12]`, and a 64×96 input should
produce `[B, C, 16, 24]`. Once the backbone exercise passes, continue to the
training step and the MLOps workflow. Architecture tuning can be a later exercise
using a larger, representative validation set.

## Tests to work with

```sh
make check
make exercise
# Individual exercises, if useful:
.venv/bin/python -m unittest discover -s exercises -k BackboneExercise -v
.venv/bin/python -m unittest discover -s exercises -k TrainingStepExercise -v
.venv/bin/python -m unittest discover -s exercises -k CheckpointExercise -v
```

`make check` runs Ruff, formatting, Basedpyright (including the exercise code), and
the regular synthetic CPU suite. It does not execute the student exercises and
stays green while the stubs are unfinished. No network, real dataset, GPU, external
head, or pretrained weights are required by either test suite.

- [tests/test_dataset.py](../tests/test_dataset.py): split preservation, grayscale values, resize behavior,
  scaling, batching, float targets, identical train/validation transforms, path
  safety, and group leakage.
- [tests/test_retrieve.py](../tests/test_retrieve.py): simulated range responses, inspection before fetching,
  selected-only extraction, verification, zero-network reuse, corruption repair,
  dimension mismatch, and refusal of full-archive responses.
- [tests/test_training_scaffold.py](../tests/test_training_scaffold.py): validation averaging, repeatable CPU setup,
  run metadata, earliest-best checkpoint selection, reload behavior, and training
  with test images deliberately absent. Test doubles isolate your unfinished code.
- **[exercises/test_training.py](test_training.py)**: `BackboneExercise` checks feature shapes and
  gradient flow; `TrainingStepExercise` checks the BCE loss, exact SGD update,
  gradient clearing, and training mode independently of the backbone;
  `CheckpointExercise` checks exact eval-logit equality after save/reload using
  your backbone and the fixture head (including saved preprocessing/settings).

Initially `make exercise` reports **three `NotImplementedError` errors**:
backbone shape and checkpoint round-trip stop at `build_backbone`; the optimizer
test stops at `train_step`. These are intentional failures, not skipped tests.
After completing both functions, all three should pass. The smoke test below then
checks integration with your real `PresenceHead`.

## Exact 60-frame smoke-test command

After implementing both stubs and placing your head at
`src/thermal_presence/presence_head.py`, run from the repository root:

```sh
make check
make exercise
.venv/bin/python -m thermal_presence.train \
  --manifest data/ltdv2/presence.csv \
  --image-root data/ltdv2 \
  --head thermal_presence.presence_head:PresenceHead \
  --channels 16 --height 64 --width 96 \
  --seed 42 --epochs 3 --batch-size 8 --learning-rate 0.001 \
  --output-dir runs/phase2-smoke
```

This uses the **60-frame manifest**, trains on its 20 train frames, selects the
best checkpoint by loss on its 20 validation frames, and never loads or evaluates
the 20 test frames. Retrieval's test-image integrity checks do not use model
predictions or affect checkpoint selection. The training CLI creates no test loader.
The balanced, validation-derived subset is a plumbing smoke test, not a benchmark.

The output directory must be new; use a new name on subsequent runs. `run.json`
contains resolved paths/config, manifest and metadata hashes, dataset revision,
source annotation hash, annotation-completeness assumption, seed, dependency
versions, preprocessing/model settings, and sample-weighted train/validation loss
per epoch. Adam, deterministic CPU algorithms, one CPU thread, and zero data-loader
workers are used. Fixed seeds reproduce runs in the same environment; matching
results across library versions or hardware are not guaranteed.

`best.pt` stores the best model/optimizer state dictionaries, epoch, validation
loss, model configuration (including the head import path), preprocessing, and
run metadata up to that epoch. Equal validation losses retain the earliest epoch.
`run.json` retains the full run history. `load_checkpoint` in
[src/thermal_presence/checkpoint.py](../src/thermal_presence/checkpoint.py) reconstructs on CPU and returns the model
in eval mode, preprocessing, and checkpoint metadata. Keep the same backbone
implementation and head module available when loading. Checkpoints are for
reconstruction/inference here; exact interrupted-run resume is not implemented.

No real training or model-quality claim is made while the exercise stubs remain.
