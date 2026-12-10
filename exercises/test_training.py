"""Run explicitly with `make exercise`; unfinished exercises should fail loudly."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from thermal_presence.checkpoint import load_checkpoint, save_checkpoint
from thermal_presence.dataset import Preprocessing
from thermal_presence.model import ModelConfig, PresenceModel, build_backbone
from thermal_presence.train import seed_cpu, train_step


class BackboneExercise(unittest.TestCase):
    def test_one_spatial_feature_map(self):
        seed_cpu(42)
        backbone = build_backbone(channels=8)
        parameters = list(backbone.parameters())
        self.assertTrue(parameters, "Register trainable CNN layers at construction time")
        for batch, height, width in ((1, 32, 48), (3, 64, 96)):
            with self.subTest(batch=batch, height=height, width=width):
                features = backbone(torch.rand(batch, 1, height, width))
                self.assertIsInstance(features, torch.Tensor)
                self.assertEqual(features.ndim, 4)
                self.assertEqual(tuple(features.shape[:2]), (batch, 8))
                self.assertGreater(min(features.shape[2:]), 0)
                self.assertTrue(torch.isfinite(features).all())
                self.assertEqual(features.dtype, torch.float32)
                features.square().mean().backward()
                self.assertTrue(
                    any(p.grad is not None and p.grad.abs().sum() > 0 for p in parameters)
                )
                backbone.zero_grad()


class TrainingStepExercise(unittest.TestCase):
    def test_bce_loss_one_optimizer_update_and_gradient_reset(self):
        seed_cpu(42)
        # This test is independent of Exercise 1 and of your external head.
        model = nn.Sequential(nn.Flatten(), nn.Linear(4, 1))
        images = torch.tensor([[[[0.0, 1.0], [0.5, 0.25]]], [[[1.0, 0.0], [0.25, 0.5]]]])
        targets = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(2):
            # Analytical SGD expectation from the raw-logit BCE gradient; no
            # reference implementation of the student's training step is needed.
            with torch.no_grad():
                logits = model(images)
                expected_loss = nn.BCEWithLogitsLoss()(logits, targets).item()
                error = (logits.sigmoid() - targets) / len(targets)
                expected_weight = model[1].weight - 0.1 * error.T @ images.flatten(1)
                expected_bias = model[1].bias - 0.1 * error.sum(0)
            for parameter in model.parameters():
                parameter.grad = torch.full_like(parameter, 99)
            model.eval()
            loss = train_step(model, (images, targets), optimizer)
            self.assertIsInstance(loss, float)
            self.assertAlmostEqual(loss, expected_loss, places=6)
            self.assertTrue(model.training)
            torch.testing.assert_close(model[1].weight, expected_weight)
            torch.testing.assert_close(model[1].bias, expected_bias)


class CheckpointExercise(unittest.TestCase):
    def test_eval_logits_equal_after_roundtrip(self):
        seed_cpu(42)
        # Test-only head isolates the backbone/checkpoint contract. Integration
        # with your own PresenceHead is checked by the documented smoke command.
        model = PresenceModel(ModelConfig(channels=8, head="tests.support:FixtureHead"))
        inputs = torch.rand(3, 1, 32, 48)
        model.train()
        model(inputs)  # Populate any BatchNorm running buffers before saving.
        model.eval()
        with torch.no_grad():
            expected = model(inputs)
        self.assertEqual(expected.shape, (3, 1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            preprocessing = Preprocessing(height=32, width=48)
            save_checkpoint(
                path,
                model,
                torch.optim.Adam(model.parameters()),
                preprocessing,
                {"seed": 42},
                epoch=1,
                validation_loss=0.5,
            )
            restored, restored_preprocessing, payload = load_checkpoint(path)
            self.assertFalse(restored.training)
            self.assertEqual(restored_preprocessing, preprocessing)
            self.assertEqual(
                payload["model_config"],
                {"channels": 8, "nc": 1, "head": "tests.support:FixtureHead"},
            )
            with torch.no_grad():
                torch.testing.assert_close(restored(inputs), expected, rtol=0, atol=0)
