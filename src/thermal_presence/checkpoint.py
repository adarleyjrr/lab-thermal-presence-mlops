"""Portable CPU state dictionaries plus reconstruction and preprocessing metadata."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch.optim import Optimizer

from thermal_presence.dataset import Preprocessing
from thermal_presence.model import ModelConfig, PresenceModel


def save_checkpoint(
    path: Path,
    model: PresenceModel,
    optimizer: Optimizer,
    preprocessing: Preprocessing,
    run: dict[str, Any],
    epoch: int,
    validation_loss: float,
) -> None:
    payload = {
        "format_version": 1,
        "model_config": asdict(model.config),
        "preprocessing": asdict(preprocessing),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "validation_loss": validation_loss,
        "run": run,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path) -> tuple[PresenceModel, Preprocessing, dict[str, Any]]:
    """Reconstruct on CPU and return in eval mode; the head module must be installed.

    Load only your own trusted checkpoints: the saved head import path selects
    Python code from your environment. No pickled model objects are used.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format")
    model = PresenceModel(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    return model, Preprocessing(**payload["preprocessing"]), payload
