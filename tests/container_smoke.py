"""Exercise built images with synthetic fixtures: python -m tests.container_smoke."""

import argparse
import json
import math
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import torch
from PIL import Image

from tests.support import write_fixture
from thermal_presence.checkpoint import load_checkpoint
from thermal_presence.dataset import sha256_file


def docker(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], check=True, capture_output=True, text=True, timeout=180
    ).stdout.strip()


def smoke_sagemaker(image: str, root: Path) -> None:
    print("SageMaker image: train command and managed artifact paths", flush=True)
    channel = root / "input/data/training"
    channel.mkdir(parents=True)
    manifest = write_fixture(channel)
    config = root / "input/config"
    config.mkdir()
    (config / "hyperparameters.json").write_text(json.dumps({"epochs": "1", "channels": "2"}))
    container = docker(
        "create",
        "--network",
        "none",
        "--mount",
        f"type=bind,src={root}/input,dst=/opt/ml/input,readonly",
        image,
        "train",
    )
    try:
        logs = docker("start", "--attach", container)
        assert '"validation_loss"' in logs
        docker("cp", f"{container}:/opt/ml/model/best.pt", str(root / "best.pt"))
        docker("cp", f"{container}:/opt/ml/output/data/run/run.json", str(root / "run.json"))
        run = json.loads((root / "run.json").read_text())
        _, _, checkpoint = load_checkpoint(root / "best.pt")
        assert run["manifest_sha256"] == sha256_file(manifest)
        assert run["model_config"]["channels"] == 2
        assert checkpoint["epoch"] == run["best_epoch"] == len(run["metrics"]) == 1
    finally:
        docker("rm", "--force", container)


def smoke(training_image: str, serving_image: str, sagemaker_image: str) -> None:
    with tempfile.TemporaryDirectory(prefix="thermal-smoke-") as directory:
        root = Path(directory)
        smoke_sagemaker(sagemaker_image, root)
        data, outputs = root / "data", root / "outputs"
        data.mkdir()
        outputs.mkdir()
        manifest = write_fixture(data, include_test=True)
        batch = [
            "run",
            "--rm",
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--mount",
            f"type=bind,src={data},dst=/data,readonly",
            "--mount",
            f"type=bind,src={outputs},dst=/outputs",
            training_image,
        ]
        print("Training image: separate CPU training and evaluation jobs", flush=True)
        docker(
            *batch,
            "thermal-train",
            "--manifest",
            "/data/presence.csv",
            "--image-root",
            "/data",
            "--output-dir",
            "/outputs/train",
            "--epochs",
            "1",
            "--channels",
            "2",
            "--height",
            "8",
            "--width",
            "12",
            "--batch-size",
            "2",
        )
        checkpoint = outputs / "train/best.pt"
        checkpoint_hash = sha256_file(checkpoint)
        docker(
            *batch,
            "thermal-evaluate",
            "--checkpoint",
            "/outputs/train/best.pt",
            "--manifest",
            "/data/presence.csv",
            "--image-root",
            "/data",
            "--output-dir",
            "/outputs/evaluation",
        )
        report = json.loads((outputs / "evaluation/metrics.json").read_text())
        assert report["device"] == "cpu"
        assert report["metrics"]["sample_count"] == 2
        assert math.isfinite(report["metrics"]["bce_loss"])
        assert report["checkpoint"]["sha256"] == checkpoint_hash
        assert report["manifest_sha256"] == sha256_file(manifest)
        assert report["preprocessing"]["height"] == 8
        assert report["preprocessing"]["width"] == 12

        # Verify installation, CPU wheels, and default non-root runtime in both targets.
        for image in (training_image, serving_image):
            docker(
                "run",
                "--rm",
                "--network",
                "none",
                image,
                "python",
                "-c",
                "import os, torch, thermal_presence; "
                "assert os.getuid() == 10001; assert torch.version.cuda is None; "
                "assert 'site-packages' in thermal_presence.__file__",
            )
        missing = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", serving_image],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert missing.returncode != 0, "Serving must fail without a checkpoint"
        assert "FileNotFoundError" in missing.stderr

        name = f"thermal-serving-smoke-{uuid.uuid4().hex[:12]}"
        print("Serving image: readiness, repeated predictions, errors, and shutdown", flush=True)
        try:
            docker(
                "run",
                "--detach",
                "--name",
                name,
                "--read-only",
                "--publish",
                "127.0.0.1::8080",
                "--mount",
                f"type=bind,src={outputs / 'train'},dst=/models,readonly",
                serving_image,
            )
            address = docker("port", name, "8080/tcp")
            base = f"http://{address}"
            deadline = time.monotonic() + 60
            while True:
                state = json.loads(docker("inspect", "--format", "{{json .State}}", name))
                if not state["Running"]:
                    raise RuntimeError("Serving container exited before becoming healthy")
                if state["Health"]["Status"] == "healthy":
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Serving image did not pass its Docker health check")
                time.sleep(0.5)
            with urllib.request.urlopen(f"{base}/health", timeout=5) as response:
                assert json.load(response) == {"status": "ready", "device": "cpu"}
            model, preprocessing, _ = load_checkpoint(checkpoint)
            image_path = data / "test/1.png"
            with Image.open(image_path) as image, torch.inference_mode():
                expected = model(preprocessing(image).unsqueeze(0)).sigmoid().item()
            request = urllib.request.Request(
                f"{base}/predict",
                data=image_path.read_bytes(),
                headers={"Content-Type": "image/png"},
            )
            for _ in range(3):
                with urllib.request.urlopen(request, timeout=5) as response:
                    result = json.load(response)
                assert math.isclose(result["probability"], expected, abs_tol=1e-6)
                assert result["label"] == int(result["probability"] >= 0.5)
                assert result["threshold"] == 0.5
            invalid = urllib.request.Request(
                f"{base}/predict",
                data=b"invalid",
                headers={"Content-Type": "image/png"},
            )
            try:
                urllib.request.urlopen(invalid, timeout=5).close()
            except urllib.error.HTTPError as error:
                assert error.code == 400
                error.close()
            else:
                raise AssertionError("Invalid image was accepted")
            with urllib.request.urlopen(f"{base}/health", timeout=5) as response:
                assert response.status == 200
            assert sha256_file(checkpoint) == checkpoint_hash
            docker("stop", "--time", "10", name)
            assert docker("inspect", "--format", "{{.State.ExitCode}}", name) in ("0", "143")
            logs = subprocess.run(
                ["docker", "logs", name], check=True, capture_output=True, text=True, timeout=10
            )
            assert "Application shutdown complete" in logs.stderr
        except BaseException:
            subprocess.run(["docker", "logs", name], check=False, timeout=10)
            raise
        finally:
            subprocess.run(["docker", "rm", "--force", name], check=False, timeout=20)
    print("All images passed synthetic CPU smoke tests.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-image", default="thermal-presence:training")
    parser.add_argument("--serving-image", default="thermal-presence:serving")
    parser.add_argument("--sagemaker-image", default="thermal-presence:sagemaker")
    args = parser.parse_args()
    smoke(args.training_image, args.serving_image, args.sagemaker_image)


if __name__ == "__main__":
    main()
