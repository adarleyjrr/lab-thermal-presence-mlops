import json
import tempfile
import unittest
from pathlib import Path

from tests.support import write_fixture
from thermal_presence.aws_job import prepare_job, stage_inputs
from thermal_presence.checkpoint import load_checkpoint
from thermal_presence.dataset import sha256_file
from thermal_presence.sagemaker import run


class AwsTrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.manifest = write_fixture(self.data, include_test=True)
        self.report = {
            "dataset_revision": "a" * 40,
            "manifest_sha256": sha256_file(self.manifest),
            "files": {
                str(path.relative_to(self.data)): {"sha256": sha256_file(path)}
                for path in self.data.glob("*/*.png")
            },
        }
        (self.data / "retrieval.json").write_text(json.dumps(self.report))

    def test_job_stages_only_verified_training_and_validation_inputs(self):
        outputs = self.root / "stack.json"
        outputs.write_text(
            json.dumps(
                [
                    {"OutputKey": "Bucket", "OutputValue": "example"},
                    {"OutputKey": "RepositoryUri", "OutputValue": "example/thermal"},
                    {"OutputKey": "RoleArn", "OutputValue": "training-role"},
                ]
            )
        )
        directory = self.root / "thermal-smoke"
        prepare_job(self.manifest, self.data, outputs, directory)
        job = json.loads((directory / "job.json").read_text())
        self.assertEqual(job["TrainingJobName"], directory.name)
        self.assertEqual(job["RoleArn"], "training-role")
        self.assertEqual(
            job["AlgorithmSpecification"]["TrainingImage"], "example/thermal:thermal-smoke"
        )
        self.assertEqual(job["AlgorithmSpecification"]["TrainingInputMode"], "File")
        self.assertEqual(job["ResourceConfig"]["InstanceCount"], 1)
        self.assertEqual(job["StoppingCondition"]["MaxRuntimeInSeconds"], 600)
        self.assertTrue(job["EnableNetworkIsolation"])
        (channel,) = job["InputDataConfig"]
        self.assertEqual(channel["ChannelName"], "training")
        self.assertEqual(
            channel["DataSource"]["S3DataSource"]["S3Uri"], "s3://example/inputs/thermal-smoke/"
        )
        self.assertEqual(job["OutputDataConfig"]["S3OutputPath"], "s3://example/outputs")
        staged = directory / "input"
        files = {
            path.relative_to(staged).as_posix() for path in staged.rglob("*") if path.is_file()
        }
        self.assertEqual(
            files,
            {
                "presence.csv",
                "presence.json",
                "train/0.png",
                "train/1.png",
                "validation/0.png",
                "validation/1.png",
            },
        )
        for name in files:
            self.assertEqual((staged / name).read_bytes(), (self.data / name).read_bytes())
        with self.assertRaises(FileExistsError):
            prepare_job(self.manifest, self.data, outputs, directory)

    def test_staging_rejects_changed_images_or_manifest(self):
        (self.data / "train/1.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Image differs"):
            stage_inputs(self.manifest, self.data, self.root / "images")
        self.manifest.write_bytes(self.manifest.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Retrieval report"):
            stage_inputs(self.manifest, self.data, self.root / "manifest")

    def test_managed_training_preserves_provenance_and_separates_artifacts(self):
        channel = self.root / "input/data/training"
        channel.parent.mkdir(parents=True)
        stage_inputs(self.manifest, self.data, channel)
        config = self.root / "input/config/hyperparameters.json"
        config.parent.mkdir()
        config.write_text(json.dumps({"epochs": "2", "seed": "7", "learning-rate": "0.002"}))
        (self.root / "model").mkdir()
        (self.root / "output/data").mkdir(parents=True)
        run(self.root)
        output = self.root / "output/data/run"
        metadata = json.loads((output / "run.json").read_text())
        _, _, checkpoint = load_checkpoint(self.root / "model/best.pt")
        self.assertFalse((output / "best.pt").exists())
        self.assertEqual(metadata["split_sizes_used"], {"train": 2, "validation": 2})
        self.assertEqual(metadata["seed"], 7)
        self.assertEqual(metadata["config"]["learning_rate"], 0.002)
        self.assertEqual(len(metadata["metrics"]), 2)
        self.assertEqual(checkpoint["epoch"], metadata["best_epoch"])
        self.assertEqual(checkpoint["run"]["manifest_sha256"], sha256_file(self.manifest))
        self.assertEqual(
            checkpoint["run"]["manifest_metadata_sha256"],
            sha256_file(self.manifest.with_suffix(".json")),
        )
        with self.assertRaises(FileExistsError):
            run(self.root)

    def test_rejects_untrusted_paths_head_and_malformed_parameters(self):
        config = self.root / "input/config/hyperparameters.json"
        config.parent.mkdir(parents=True)
        for params in ({"output-dir": "/tmp"}, {"head": "other:Head"}, {"epochs": 2}, []):
            with self.subTest(params=params), self.assertRaisesRegex(ValueError, "hyperparameters"):
                config.write_text(json.dumps(params))
                run(self.root)
