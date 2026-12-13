# Evaluation guide

[Back to the project README](../README.md)

The evaluator loads a validation-selected checkpoint through the shared
`load_checkpoint` function, reconstructs the model on CPU, and uses its saved
grayscale, resize, and scaling settings. There are no model or preprocessing
overrides. Keep the original backbone implementation and saved head module
installed; load only trusted checkpoints, as described in the training guide.

## Smoke-test command

Run from the repository root using Python 3.12. Run `make setup` if needed, then
complete the [training smoke test](training.md#exact-60-frame-smoke-test-command)
to produce `runs/phase2-smoke/best.pt` and retrieve the manifest images.

```sh
.venv/bin/python -m thermal_presence.evaluate \
  --checkpoint runs/phase2-smoke/best.pt \
  --manifest data/ltdv2/presence.csv \
  --image-root data/ltdv2 \
  --split test --threshold 0.5 --batch-size 8 \
  --output-dir runs/phase3-smoke
```

The equivalent installed entry point is `.venv/bin/thermal-evaluate`. This command
evaluates the 20 test frames, prints the metrics as JSON, and writes the full
report to `runs/phase3-smoke/metrics.json`. Use a new output directory for each
run: existing directories, including incomplete runs, are never overwritten.
This balanced subset was derived from the LTDv2 validation export; it remains a
pipeline smoke test, not the official benchmark or an estimate of natural prevalence.

## Metrics and split isolation

Only the requested split's images are opened. `--split` accepts `test` (default)
or `validation`; training images are never evaluated. The manifest loader validates
binary labels, both-class coverage in every split, unique frames/references, and
group-disjoint assignments. Evaluation requires the exact manifest and adjacent
JSON metadata used in training, verified by SHA-256 against the checkpoint.
Paths may change, but contents must match. This prevents a replacement manifest
from silently moving training frames into the test set. Evaluating a new external
dataset is outside this initial CLI's scope.

The model runs in eval mode under inference mode, without gradients or optimizer
updates, using one CPU thread, deterministic algorithms, and zero loader workers.
Neither model selection nor threshold search occurs during evaluation.

- **BCE loss:** `BCEWithLogitsLoss` on raw logits, summed across batches and
  divided by the number of samples. A short final batch has the correct weight.
- **Prediction:** person present (label 1) when `sigmoid(logit) >= threshold`.
  The default threshold is 0.5; equality counts as positive. Thresholds must be
  finite and in `[0, 1]`.
- **Precision:** `TP / (TP + FP)` for person presence.
- **Recall:** `TP / (TP + FN)` for person presence.
- **F1:** `2*TP / (2*TP + FP + FN)`.
- **Confusion matrix:** `counts = [[TN, FP], [FN, TP]]`, with labels `[0, 1]`,
  true labels as rows and predicted labels as columns, explicitly recorded in JSON.

Undefined precision, recall, or F1 is reported as `0.0` (`zero_division: 0`).
The report includes the sample count. Empty input, malformed output shapes,
nonfinite logits/loss, and nonbinary targets fail instead of producing misleading
metrics. The checkpoint is read only.

## Threshold policy

Start with the fixed default 0.5. If a different operating point is needed, use
only validation data to choose it, recording the selection criterion and validation
results separately. Use `--split validation --threshold <candidate>` and a new
output directory for each assessment. Validation evaluation does not require test
images to exist. Automatic threshold optimization is not implemented.

Freeze the checkpoint and threshold before evaluating test, then pass the chosen
value with `--threshold`. Never choose or revise the threshold, model, or promotion
gate using test metrics. The CLI records the supplied threshold but cannot verify
how a caller selected it. Test evaluation is held-out assessment; validation is
for tuning and model selection.

## Saved provenance and verification

`metrics.json` includes a report format version, resolved checkpoint/manifest/image
root/output paths, split, batch size, threshold and decision rule, CPU execution
settings, metric definitions, model configuration, and saved preprocessing.
It also records the checkpoint SHA-256, selected epoch and validation loss,
embedded training-run metadata, manifest and adjacent metadata SHA-256 values,
dataset revision, source annotation hash, annotation-completeness assumption,
and Python/PyTorch/Pillow versions.

The manifest hashes identify the selection and split assignments; they do not
rehash image contents. Use the retrieval workflow's `retrieval.json` and integrity
checks to verify local images. As in training, dataset revision is supplied
provenance, not authentication of arbitrary files against the upstream dataset.

```sh
make check
# Run only the synthetic evaluation tests:
.venv/bin/python -m unittest discover -s tests -p 'test_evaluation.py' -v
```

Synthetic CPU tests cover hand-calculated metrics, short batches, threshold ties
and endpoints, zero divisions, invalid inputs, eval/inference behavior, unchanged
weights, saved preprocessing, provenance, manifest mismatch rejection, output
overwrite protection, split isolation, and a subprocess CLI run with a generated
checkpoint. They need no downloaded images, network, GPU, or pretrained weights.
