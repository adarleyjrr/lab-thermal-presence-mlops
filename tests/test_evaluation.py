import json
import math
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from tests.support import write_fixture
from thermal_presence.checkpoint import load_checkpoint
from thermal_presence.dataset import Preprocessing, sha256_file
from thermal_presence.evaluate import EvaluationConfig, binary_metrics, run_evaluation
from thermal_presence.model import ModelConfig
from thermal_presence.train import TrainConfig, run_training


def logit_loader(logits, targets, batch_size=2):
    return DataLoader(
        TensorDataset(
            torch.tensor(logits, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)
        ),
        batch_size=batch_size,
    )


class BinaryMetricsTests(unittest.TestCase):
    def test_known_counts_threshold_tie_and_sample_weighted_bce(self):
        logits = [[-2.0], [0.0], [-1.0], [2.0], [1.0]]
        targets = [[0.0], [0.0], [1.0], [1.0], [1.0]]
        metrics = binary_metrics(nn.Identity(), logit_loader(logits, targets))
        expected_loss = (
            sum(math.log1p(math.exp(x[0])) - y[0] * x[0] for x, y in zip(logits, targets)) / 5
        )
        self.assertAlmostEqual(metrics["bce_loss"], expected_loss, places=6)
        self.assertEqual(metrics["sample_count"], 5)
        self.assertEqual(metrics["confusion_matrix"]["counts"], [[1, 1], [1, 2]])
        for key in ("precision", "recall", "f1"):
            self.assertAlmostEqual(metrics[key], 2 / 3)
        changed = binary_metrics(nn.Identity(), logit_loader(logits, targets), threshold=0.8)
        self.assertEqual(changed["confusion_matrix"]["counts"], [[2, 0], [2, 1]])
        self.assertEqual(changed["bce_loss"], metrics["bce_loss"])
        self.assertEqual(changed["precision"], 1)
        self.assertAlmostEqual(changed["recall"], 1 / 3)
        self.assertEqual(changed["f1"], 0.5)

    def test_zero_division_and_threshold_endpoints(self):
        for targets in ([[0.0], [1.0]], [[0.0], [0.0]]):
            metrics = binary_metrics(nn.Identity(), logit_loader([[-2.0], [-1.0]], targets))
            for key in ("precision", "recall", "f1"):
                self.assertEqual(metrics[key], 0.0)
        for threshold, counts in ((0.0, [[0, 1], [0, 1]]), (1.0, [[1, 0], [1, 0]])):
            metrics = binary_metrics(
                nn.Identity(), logit_loader([[0.0], [0.0]], [[0.0], [1.0]]), threshold
            )
            self.assertEqual(metrics["confusion_matrix"]["counts"], counts)

    def test_eval_mode_no_gradients_or_parameter_updates(self):
        model = nn.Sequential(nn.Dropout(0.9), nn.Linear(1, 1))
        before = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            model.eval()
            expected = nn.BCEWithLogitsLoss()(model(torch.ones(3, 1)), torch.zeros(3, 1)).item()
        model.train()
        states = []
        hook = model.register_forward_pre_hook(
            lambda module, inputs: states.append((module.training, torch.is_grad_enabled()))
        )
        metrics = binary_metrics(model, logit_loader([[1.0]] * 3, [[0.0]] * 3))
        hook.remove()
        self.assertAlmostEqual(metrics["bce_loss"], expected, places=6)
        self.assertEqual(states, [(False, False), (False, False)])
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_invalid_thresholds_shapes_values_and_empty_loader(self):
        for threshold in (-0.1, 1.1, math.nan, math.inf):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "Threshold"):
                binary_metrics(nn.Identity(), logit_loader([[0.0]], [[0.0]]), threshold)
        for logits, targets in (
            ([[math.nan]], [[0.0]]),
            ([[math.inf]], [[0.0]]),
            ([[0.0]], [[0.5]]),
            ([[0.0]], [[math.nan]]),
            ([[0.0, 1.0]], [[0.0]]),
            ([0.0], [0.0]),
        ):
            with self.subTest(logits=logits, targets=targets), self.assertRaises(ValueError):
                binary_metrics(nn.Identity(), logit_loader(logits, targets))
        with self.assertRaisesRegex(ValueError, "empty"):
            binary_metrics(nn.Identity(), logit_loader([], []))


class EvaluationPipelineTests(unittest.TestCase):
    def prepare(self, root: Path, include_test: bool = False) -> EvaluationConfig:
        manifest = write_fixture(root, include_test=include_test)
        run_training(
            TrainConfig(manifest, root, root / "train-run", epochs=1, batch_size=2),
            ModelConfig(channels=2),
            Preprocessing(height=8, width=12),
        )
        return EvaluationConfig(root / "train-run/best.pt", manifest, root, root / "evaluation")

    def test_saved_preprocessing_provenance_and_cli_with_only_test_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.prepare(root, include_test=True)
            for split in ("train", "validation"):
                for path in (root / split).glob("*.png"):
                    path.unlink()
            model, preprocessing, checkpoint = load_checkpoint(config.checkpoint)
            before_hash = sha256_file(config.checkpoint)
            seen = []
            hook = model.register_forward_pre_hook(
                lambda module, inputs: seen.append(inputs[0].clone())
            )
            with patch(
                "thermal_presence.evaluate.load_checkpoint",
                return_value=(model, preprocessing, checkpoint),
            ) as load:
                report = run_evaluation(config)
            hook.remove()
            load.assert_called_once_with(config.checkpoint)
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0].shape, (2, 1, 8, 12))
            torch.testing.assert_close(seen[0][0], torch.zeros(1, 8, 12))
            torch.testing.assert_close(seen[0][1], torch.full((1, 8, 12), 76 / 255))
            self.assertEqual(report["preprocessing"], asdict(preprocessing))
            self.assertEqual(report["checkpoint"]["sha256"], before_hash)
            self.assertEqual(sha256_file(config.checkpoint), before_hash)
            self.assertEqual(report["checkpoint"]["epoch"], checkpoint["epoch"])
            self.assertEqual(report["checkpoint"]["training_run"], checkpoint["run"])
            self.assertEqual(report["manifest_sha256"], sha256_file(config.manifest))
            self.assertEqual(
                report["manifest_metadata_sha256"],
                sha256_file(config.manifest.with_suffix(".json")),
            )
            self.assertEqual(report["dataset_revision"], "a" * 40)
            self.assertEqual(report["source_sha256"], "b" * 64)
            self.assertTrue(report["annotation_completeness_assumption"])
            self.assertEqual(report["device"], "cpu")
            self.assertEqual(report["config"]["split"], "test")
            self.assertEqual(report["config"]["threshold"], 0.5)
            self.assertEqual(report["metrics"]["sample_count"], 2)
            self.assertEqual(report, json.loads((config.output_dir / "metrics.json").read_text()))
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "thermal_presence.evaluate",
                    "--checkpoint",
                    str(config.checkpoint),
                    "--manifest",
                    str(config.manifest),
                    "--image-root",
                    str(root),
                    "--output-dir",
                    str(root / "cli"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(completed.stdout), report["metrics"])
            self.assertEqual(
                json.loads((root / "cli/metrics.json").read_text())["metrics"], report["metrics"]
            )
            with self.assertRaises(FileExistsError):
                run_evaluation(config)
            self.assertEqual(report, json.loads((config.output_dir / "metrics.json").read_text()))

    def test_validation_evaluation_never_opens_test_or_train_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(self.prepare(root), split="validation", threshold=0.7)
            for path in (root / "train").glob("*.png"):
                path.unlink()
            report = run_evaluation(config)
            self.assertEqual(report["metrics"]["sample_count"], 2)
            self.assertEqual(report["config"]["split"], "validation")
            self.assertEqual(report["config"]["threshold"], 0.7)

    def test_rejects_changed_manifest_or_metadata_before_image_access(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.prepare(Path(directory))
            for path in (config.manifest, config.manifest.with_suffix(".json")):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "does not match"):
                    run_evaluation(config)
                self.assertFalse(config.output_dir.exists())
                path.write_bytes(original)

    def test_invalid_configuration(self):
        config = EvaluationConfig(
            Path("best.pt"), Path("manifest.csv"), Path("images"), Path("out")
        )
        for changes in ({"split": "train"}, {"batch_size": 0}, {"threshold": math.nan}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(config, **changes)
