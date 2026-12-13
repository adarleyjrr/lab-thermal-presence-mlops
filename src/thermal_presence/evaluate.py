"""CPU binary presence evaluation with a fixed threshold and artifact provenance."""

import argparse
import json
import math
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import PIL
import torch
from torch import nn
from torch.utils.data import DataLoader

from thermal_presence.checkpoint import load_checkpoint
from thermal_presence.dataset import PresenceDataset, sha256_file
from thermal_presence.retrieve import write_json


def validate_threshold(threshold: float) -> None:
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and in [0, 1]")


@dataclass(frozen=True)
class EvaluationConfig:
    checkpoint: Path
    manifest: Path
    image_root: Path
    output_dir: Path
    split: str = "test"
    batch_size: int = 8
    threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.split not in ("validation", "test"):
            raise ValueError("Evaluation split must be validation or test")
        if self.batch_size < 1:
            raise ValueError("Batch size must be positive")
        validate_threshold(self.threshold)


@torch.inference_mode()
def binary_metrics(model: nn.Module, loader: DataLoader, threshold: float = 0.5) -> dict[str, Any]:
    """Sample-mean BCE and positive-class metrics; undefined ratios are zero.

    Inputs and model run on CPU in eval mode, without gradients or updates.
    Predictions are positive when sigmoid(logit) >= the supplied fixed threshold.
    """
    validate_threshold(threshold)
    model.cpu().eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss, count = 0.0, 0
    tn = fp = fn = tp = 0
    for images, targets in loader:
        images, targets = images.cpu(), targets.cpu()
        logits = model(images)
        if logits.shape != targets.shape or logits.ndim != 2 or logits.shape[1] != 1:
            raise ValueError("Expected matching [B,1] logits and targets")
        if not torch.isfinite(logits).all() or not ((targets == 0) | (targets == 1)).all():
            raise ValueError("Expected finite logits and binary targets")
        loss = criterion(logits, targets).item()
        if not math.isfinite(loss):
            raise ValueError("Nonfinite evaluation loss")
        total_loss += loss
        count += targets.numel()
        predicted = logits.sigmoid() >= threshold
        positive = targets == 1
        tn += int((~predicted & ~positive).sum().item())
        fp += int((predicted & ~positive).sum().item())
        fn += int((~predicted & positive).sum().item())
        tp += int((predicted & positive).sum().item())
    if not count:
        raise ValueError("Cannot evaluate an empty split")
    return {
        "sample_count": count,
        "bce_loss": total_loss / count,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "confusion_matrix": {
            "labels": [0, 1],
            "rows": "true_label",
            "columns": "predicted_label",
            "counts": [[tn, fp], [fn, tp]],
        },
    }


def run_evaluation(config: EvaluationConfig) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, preprocessing, checkpoint = load_checkpoint(config.checkpoint)
    metadata_path = config.manifest.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    hashes = {
        "manifest_sha256": sha256_file(config.manifest),
        "manifest_metadata_sha256": sha256_file(metadata_path),
    }
    # Keep the original split assignments: a replacement manifest could put
    # training frames into the held-out split, even if it is internally disjoint.
    for key, value in hashes.items():
        if checkpoint["run"].get(key) != value:
            raise ValueError(f"Evaluation {key} does not match the training checkpoint")
    dataset = PresenceDataset(config.manifest, config.image_root, config.split, preprocessing)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)
    config.output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "format_version": 1,
        "config": {
            key: str(value.resolve()) if isinstance(value, Path) else value
            for key, value in asdict(config).items()
        },
        "checkpoint": {
            "path": str(config.checkpoint.resolve()),
            "sha256": sha256_file(config.checkpoint),
            "epoch": checkpoint["epoch"],
            "validation_loss": checkpoint["validation_loss"],
            "training_run": checkpoint["run"],
        },
        **hashes,
        "dataset_revision": metadata["dataset_revision"],
        "source_sha256": metadata["source_sha256"],
        "annotation_completeness_assumption": metadata["selection_criteria"]["assume_complete"],
        "model_config": checkpoint["model_config"],
        "preprocessing": asdict(preprocessing),
        "device": "cpu",
        "num_threads": 1,
        "num_workers": 0,
        "deterministic_algorithms": True,
        "threshold_policy": "fixed input; no threshold tuning performed",
        "decision_rule": "sigmoid(logit) >= threshold",
        "zero_division": 0,
        "loss": "BCEWithLogitsLoss; mean over samples",
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "pillow": PIL.__version__,
        },
        "metrics": binary_metrics(model, loader, config.threshold),
    }
    write_json(config.output_dir / "metrics.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fixed probability threshold; choose using validation only, never test results",
    )
    args = parser.parse_args()
    report = run_evaluation(EvaluationConfig(**vars(args)))
    print(json.dumps(report["metrics"], sort_keys=True))


if __name__ == "__main__":
    main()
