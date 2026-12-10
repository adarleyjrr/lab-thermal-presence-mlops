"""Test-only fixtures. FixtureHead is not the user's PresenceHead or a baseline."""

import csv
import json
from pathlib import Path

from PIL import Image
from torch import Tensor, nn


class FixtureHead(nn.Module):
    def __init__(self, nc: int, ch: int) -> None:
        super().__init__()
        if nc != 1:
            raise ValueError("Expected nc=1")
        self.layers = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(ch, nc)
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.layers(features)


def fixture_backbone(channels: int) -> nn.Module:
    return nn.Conv2d(1, channels, kernel_size=1)


def write_fixture(root: Path, include_test: bool = False) -> Path:
    manifest = root / "presence.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_id", "image_reference", "group_id", "split", "label"])
        for split in ("train", "validation", "test"):
            for label in (0, 1):
                reference = f"{split}/{label}.png"
                writer.writerow([f"{split}-{label}", reference, split, split, label])
                if split != "test" or include_test:
                    path = root / reference
                    path.parent.mkdir(exist_ok=True)
                    Image.new("RGB", (4, 2), (255, 0, 0) if label else (0, 0, 0)).save(path)
    manifest.with_suffix(".json").write_text(
        json.dumps(
            {
                "dataset_revision": "a" * 40,
                "source_sha256": "b" * 64,
                "selection_criteria": {"assume_complete": True},
            }
        )
    )
    return manifest
