"""Adapt the SageMaker Training file contract to the existing CPU trainer."""

import json
import shutil
from pathlib import Path

from thermal_presence import train

HYPERPARAMETERS = {"epochs", "batch-size", "learning-rate", "seed", "channels", "height", "width"}


def run(root: Path) -> None:
    channel = root / "input/data/training"
    config = root / "input/config/hyperparameters.json"
    params = json.loads(config.read_text()) if config.exists() else {}
    if not isinstance(params, dict) or not all(isinstance(value, str) for value in params.values()):
        raise ValueError("Expected a JSON object of string hyperparameters")
    unknown = params.keys() - HYPERPARAMETERS
    if unknown:
        raise ValueError(f"Unsupported training hyperparameters: {sorted(unknown)}")

    output = root / "output/data/run"
    model = root / "model/best.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    if model.exists():
        raise FileExistsError(model)
    train.main(
        [
            "--manifest",
            str(channel / "presence.csv"),
            "--image-root",
            str(channel),
            "--output-dir",
            str(output),
            *(f"--{name}={value}" for name, value in params.items()),
        ]
    )
    shutil.move(output / "best.pt", model)


def main() -> None:
    root = Path("/opt/ml")
    try:
        run(root)
    except (Exception, SystemExit) as error:
        failure = root / "output/failure"
        failure.parent.mkdir(parents=True, exist_ok=True)
        message = "Invalid training arguments" if isinstance(error, SystemExit) else str(error)
        failure.write_bytes(message.encode()[:1024])
        raise
