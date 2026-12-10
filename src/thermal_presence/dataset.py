"""Manifest loading and the single, deterministic train/validation preprocessing path."""

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from thermal_presence.data import SPLITS, ManifestRow, validate_splits


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_path(root: Path, reference: str) -> Path:
    relative = PurePosixPath(reference)
    if relative.is_absolute() or ".." in relative.parts or "\\" in reference:
        raise ValueError(f"Unsafe image reference: {reference}")
    path = (root / reference).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError(f"Image escapes root: {reference}")
    return path


def read_manifest(path: Path) -> list[ManifestRow]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [
            ManifestRow(
                frame_id=r["frame_id"],
                image_reference=r["image_reference"],
                group_id=r["group_id"],
                split=r["split"],
                label=int(r["label"]),
            )
            for r in csv.DictReader(stream)
        ]
    for key in ("frame_id", "image_reference"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key}")
    if any(r["split"] not in SPLITS or r["label"] not in (0, 1) for r in rows):
        raise ValueError("Invalid split or binary label")
    validate_splits(rows)
    return rows


@dataclass(frozen=True)
class Preprocessing:
    height: int = 64
    width: int = 96
    grayscale: str = "Pillow.convert('L'): 8-bit luminance"
    resize: str = "Pillow bilinear, stretch to (width, height)"
    scaling: str = "float32 / 255; range [0, 1]"

    def __post_init__(self) -> None:
        if self.height < 1 or self.width < 1:
            raise ValueError("Image dimensions must be positive")
        if (self.grayscale, self.resize, self.scaling) != (
            "Pillow.convert('L'): 8-bit luminance",
            "Pillow bilinear, stretch to (width, height)",
            "float32 / 255; range [0, 1]",
        ):
            raise ValueError("Unsupported preprocessing settings")

    def __call__(self, image: Image.Image) -> Tensor:
        gray = image.convert("L").resize((self.width, self.height), Image.Resampling.BILINEAR)
        pixels = torch.frombuffer(bytearray(gray.tobytes()), dtype=torch.uint8)
        return pixels.reshape(1, self.height, self.width).to(torch.float32).div_(255)


class PresenceDataset(Dataset[tuple[Tensor, Tensor]]):
    """Keep the manifest order and assignments; return [1,H,W], float32 [1].

    There is no augmentation or split generation here. The same Preprocessing
    object is used for training and validation. Images load lazily, so constructing
    a training dataset never opens any validation/test image.
    """

    def __init__(
        self,
        manifest: Path,
        image_root: Path,
        split: str,
        preprocessing: Preprocessing = Preprocessing(),
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        self.rows = [r for r in read_manifest(manifest) if r["split"] == split]
        self.paths = [image_path(image_root, r["image_reference"]) for r in self.rows]
        self.preprocessing = preprocessing

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        with Image.open(self.paths[index]) as image:
            inputs = self.preprocessing(image)
        return inputs, torch.tensor([self.rows[index]["label"]], dtype=torch.float32)
