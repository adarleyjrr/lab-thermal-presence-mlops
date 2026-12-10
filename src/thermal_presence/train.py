"""CPU training scaffold. Complete train_step and model.build_backbone to run it."""

import argparse
import json
import math
import platform
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import PIL
import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from thermal_presence.checkpoint import save_checkpoint
from thermal_presence.dataset import Preprocessing, PresenceDataset, sha256_file
from thermal_presence.model import ModelConfig, PresenceModel
from thermal_presence.retrieve import write_json


def train_step(model: nn.Module, batch: tuple[Tensor, Tensor], optimizer: Optimizer) -> float:
    """EXERCISE 2: perform exactly one optimizer update; return float mean loss.

    batch = (images, targets): float32 [B,1,H,W] and float32 [B,1].
    Put model in training mode, clear gradients, compute raw [B,1] logits,
    require matching target shape, compute nn.BCEWithLogitsLoss(), backpropagate,
    and step the optimizer. Return loss.item() (a detached Python float).
    Do not sigmoid logits or threshold targets before computing the loss.
    Clear gradients each call; validation switches the model to eval mode.

    Contract test: exercises/test_training.py::TrainingStepExercise.
    """
    model.train()
    model.zero_grad()

    images, targets = batch
    logits = model(images)
    if logits.shape != targets.shape or logits.ndim != 2 or logits.shape[1] != 1:
        raise ValueError("Expected matching [B, 1] shape for logits and targets")

    criterion = nn.BCEWithLogitsLoss()
    loss = criterion(logits, targets)

    loss.backward()
    optimizer.step()
    return loss.item()


@dataclass(frozen=True)
class TrainConfig:
    manifest: Path
    image_root: Path
    output_dir: Path
    epochs: int = 3
    batch_size: int = 8
    learning_rate: float = 0.001
    seed: int = 42

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("Epochs and batch size must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not 0 <= self.seed < 2**63:
            raise ValueError("Seed must be in [0, 2**63)")


def seed_cpu(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def validation_loss(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    total, count = 0.0, 0
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    for images, targets in loader:
        logits = model(images)
        if logits.shape != targets.shape or logits.ndim != 2 or logits.shape[1] != 1:
            raise ValueError("Expected matching [B,1] logits and targets")
        total += criterion(logits, targets).item()
        count += targets.numel()
    return total / count


def run_training(
    config: TrainConfig,
    model_config: ModelConfig | None = None,
    preprocessing: Preprocessing | None = None,
) -> dict[str, Any]:
    model_config = model_config or ModelConfig()
    preprocessing = preprocessing or Preprocessing()
    seed_cpu(config.seed)
    metadata_path = config.manifest.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    assumption = metadata["selection_criteria"]["assume_complete"]
    # Only these two splits are ever opened by training. No test loader exists.
    train_data = PresenceDataset(config.manifest, config.image_root, "train", preprocessing)
    validation_data = PresenceDataset(
        config.manifest, config.image_root, "validation", preprocessing
    )
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_data, batch_size=config.batch_size, shuffle=True, generator=generator, num_workers=0
    )
    valid_loader = DataLoader(
        validation_data, batch_size=config.batch_size, shuffle=False, num_workers=0
    )
    model = PresenceModel(model_config).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    # Refuse to overwrite a previous run, including a partially completed one.
    config.output_dir.mkdir(parents=True, exist_ok=False)
    resolved = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in asdict(config).items()
    }
    run: dict[str, Any] = {
        "config": resolved,
        "model_config": asdict(model_config),
        "preprocessing": asdict(preprocessing),
        "manifest_sha256": sha256_file(config.manifest),
        "manifest_metadata_sha256": sha256_file(metadata_path),
        "dataset_revision": metadata["dataset_revision"],
        "annotation_completeness_assumption": assumption,
        "source_sha256": metadata["source_sha256"],
        "seed": config.seed,
        "device": "cpu",
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "checkpoint_selection": "lowest validation loss; earliest epoch wins ties",
        "split_sizes_used": {"train": len(train_data), "validation": len(validation_data)},
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "pillow": PIL.__version__,
        },
        "metrics": [],
    }
    write_json(config.output_dir / "run.json", run)
    best = math.inf
    for epoch in range(1, config.epochs + 1):
        total = 0.0
        for images, targets in train_loader:
            loss = train_step(model, (images, targets), optimizer)
            if not isinstance(loss, float) or not math.isfinite(loss):
                raise ValueError("train_step must return a finite Python float")
            total += loss * images.shape[0]
        valid_loss = validation_loss(model, valid_loader)
        if not math.isfinite(valid_loss):
            raise ValueError("Nonfinite validation loss")
        metrics = {
            "epoch": epoch,
            "train_loss": total / len(train_data),
            "validation_loss": valid_loss,
        }
        run["metrics"].append(metrics)
        if valid_loss < best:
            best = valid_loss
            run["best_epoch"] = epoch
            run["best_validation_loss"] = best
            save_checkpoint(
                config.output_dir / "best.pt",
                model,
                optimizer,
                preprocessing,
                run,
                epoch,
                valid_loss,
            )
        write_json(config.output_dir / "run.json", run)
        print(json.dumps(metrics), flush=True)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument(
        "--head", default=ModelConfig().head, help="module:PresenceHead import path"
    )
    args = parser.parse_args()
    run_training(
        TrainConfig(
            args.manifest,
            args.image_root,
            args.output_dir,
            args.epochs,
            args.batch_size,
            args.learning_rate,
            args.seed,
        ),
        ModelConfig(channels=args.channels, head=args.head),
        Preprocessing(height=args.height, width=args.width),
    )


if __name__ == "__main__":
    main()
