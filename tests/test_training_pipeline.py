import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from tests.support import fixture_backbone, write_fixture
from thermal_presence.checkpoint import load_checkpoint
from thermal_presence.dataset import Preprocessing, sha256_file
from thermal_presence.model import ModelConfig
from thermal_presence.train import TrainConfig, run_training, validation_loss


class TrainingPipelineTests(unittest.TestCase):
    def test_validation_mean_handles_short_batch_without_updates(self):
        model = nn.Linear(1, 1)
        images, targets = torch.tensor([[0.0], [1.0], [2.0]]), torch.tensor([[0.0], [1.0], [0.0]])
        expected = nn.BCEWithLogitsLoss()(model(images), targets).item()
        loader = DataLoader(TensorDataset(images, targets), batch_size=2)
        self.assertAlmostEqual(validation_loss(model, loader), expected, places=6)
        self.assertFalse(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_run_provenance_best_checkpoint_roundtrip_and_no_test_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_fixture(root)
            preprocessing = Preprocessing(height=8, width=12)
            config = TrainConfig(manifest, root, root / "run", epochs=3, batch_size=1)
            model_config = ModelConfig(channels=4, head="tests.support:FixtureHead")
            captured = []

            def fake_step(model, batch, optimizer):
                captured.append(batch[1].item())
                # Distinct epoch states let the test detect saving the last model
                # instead of the best, independently of the optimizer behavior.
                with torch.no_grad():
                    next(model.parameters()).add_(0.01)
                return 0.75

            with (
                patch("thermal_presence.model.build_backbone", side_effect=fixture_backbone),
                patch("thermal_presence.train.train_step", side_effect=fake_step) as step,
                patch("thermal_presence.train.validation_loss", side_effect=[0.25, 0.5, 0.25]),
            ):
                run = run_training(config, model_config, preprocessing)
                restored, restored_preprocessing, checkpoint = load_checkpoint(root / "run/best.pt")
                self.assertEqual(step.call_count, 6)
                first_order = captured[:]
                captured.clear()
                with patch("thermal_presence.train.validation_loss", side_effect=[0.25, 0.5, 0.25]):
                    run_training(
                        TrainConfig(manifest, root, root / "repeat", epochs=3, batch_size=1),
                        model_config,
                        preprocessing,
                    )
                second, _, _ = load_checkpoint(root / "repeat/best.pt")
            self.assertEqual(captured, first_order)
            self.assertEqual(restored_preprocessing, preprocessing)
            self.assertFalse(restored.training)
            inputs = torch.rand(2, 1, 8, 12)
            with torch.no_grad():
                torch.testing.assert_close(restored(inputs), second(inputs), rtol=0, atol=0)
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(checkpoint["validation_loss"], 0.25)
            self.assertEqual(len(checkpoint["run"]["metrics"]), 1)
            self.assertEqual(run["best_epoch"], 1)
            self.assertEqual(len(run["metrics"]), 3)
            self.assertEqual(run["manifest_sha256"], sha256_file(manifest))
            self.assertEqual(run["dataset_revision"], "a" * 40)
            self.assertTrue(run["annotation_completeness_assumption"])
            self.assertEqual(run["split_sizes_used"], {"train": 2, "validation": 2})
            self.assertEqual(run, json.loads((root / "run/run.json").read_text()))
