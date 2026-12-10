import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from tests.support import write_fixture
from thermal_presence.dataset import Preprocessing, PresenceDataset, image_path, read_manifest


class DatasetTests(unittest.TestCase):
    def test_splits_grayscale_resize_and_float_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_fixture(root)
            preprocessing = Preprocessing(height=8, width=12)
            datasets = [
                PresenceDataset(manifest, root, split, preprocessing)
                for split in ("train", "validation")
            ]
            for dataset, split in zip(datasets, ("train", "validation")):
                self.assertEqual(len(dataset), 2)
                self.assertEqual([r["split"] for r in dataset.rows], [split, split])
                black, negative = dataset[0]
                red, positive = dataset[1]
                self.assertEqual(red.shape, (1, 8, 12))
                self.assertEqual(red.dtype, torch.float32)
                torch.testing.assert_close(red, torch.full_like(red, 76 / 255))
                self.assertEqual(black.count_nonzero().item(), 0)
                self.assertEqual(negative.shape, (1,))
                self.assertEqual(negative.dtype, torch.float32)
                self.assertEqual(negative.item(), 0)
                self.assertEqual(positive.item(), 1)
            torch.testing.assert_close(datasets[0][1][0], datasets[1][1][0], rtol=0, atol=0)
            batch = next(iter(torch.utils.data.DataLoader(datasets[0], batch_size=2)))
            self.assertEqual(batch[0].shape, (2, 1, 8, 12))
            self.assertEqual(batch[1].shape, (2, 1))
            # Missing test files are intentionally never opened by train/validation.
            with self.assertRaises(FileNotFoundError):
                PresenceDataset(manifest, root, "test")[0]

    def test_bilinear_resize_and_scaling_endpoints(self):
        image = Image.new("L", (2, 1))
        image.putdata([0, 255])
        result = Preprocessing(height=1, width=3)(image)
        torch.testing.assert_close(result, torch.tensor([[[0, 128 / 255, 1]]]))

    def test_rejects_leakage_and_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_fixture(root)
            manifest.write_text(
                manifest.read_text().replace(",validation,validation,", ",train,validation,")
            )
            with self.assertRaisesRegex(ValueError, "leakage"):
                read_manifest(manifest)
            for reference in ("../escape.png", "/absolute.png", "a\\b.png"):
                with self.assertRaises(ValueError):
                    image_path(root, reference)
