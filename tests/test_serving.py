import asyncio
import io
import json
import math
import pickle
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch import nn

from thermal_presence.checkpoint import load_checkpoint, save_checkpoint
from thermal_presence.dataset import Preprocessing, sha256_file
from thermal_presence.model import ModelConfig, PresenceModel
from thermal_presence.serve import ServingConfig, create_app


def image_bytes(format="PNG"):
    stream = io.BytesIO()
    Image.new("RGB", (9, 5), (255, 0, 0)).save(stream, format=format)
    return stream.getvalue()


class ServingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = Path(self.directory.name) / "best.pt"
        model = PresenceModel(ModelConfig(channels=2))
        save_checkpoint(
            self.checkpoint,
            model,
            torch.optim.SGD(model.parameters(), lr=0.1),
            Preprocessing(height=8, width=12),
            {},
            epoch=1,
            validation_loss=0.7,
        )
        self.config = ServingConfig(self.checkpoint)

    def test_saved_preprocessing_predictions_and_single_load_without_updates(self):
        model, preprocessing, payload = load_checkpoint(self.checkpoint)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        checkpoint_hash = sha256_file(self.checkpoint)
        seen = []
        hook = model.register_forward_pre_hook(
            lambda module, inputs: seen.append(
                (inputs[0].clone(), module.training, torch.is_grad_enabled())
            )
        )
        self.addCleanup(hook.remove)
        with (
            patch(
                "thermal_presence.serve.load_checkpoint",
                return_value=(model, preprocessing, payload),
            ) as load,
            TestClient(create_app(self.config)) as client,
        ):
            self.assertEqual(client.get("/health").json(), {"status": "ready", "device": "cpu"})
            for format, media in (("PNG", "image/png"), ("JPEG", "image/jpeg")):
                body = image_bytes(format)
                with Image.open(io.BytesIO(body)) as image, torch.inference_mode():
                    expected = model(preprocessing(image).unsqueeze(0)).sigmoid().item()
                for _ in range(2):
                    response = client.post(
                        "/predict", content=body, headers={"Content-Type": media}
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(
                        response.json(),
                        {
                            "probability": expected,
                            "label": int(expected >= 0.5),
                            "threshold": 0.5,
                        },
                    )
            load.assert_called_once_with(self.checkpoint)
        # First forward is the readiness warmup; subsequent inputs use saved dimensions.
        for inputs, training, gradients in seen:
            self.assertEqual(inputs.shape, (1, 1, 8, 12))
            self.assertEqual(inputs.device.type, "cpu")
            self.assertEqual(inputs.dtype, torch.float32)
            self.assertFalse(training)
            self.assertFalse(gradients)
        torch.testing.assert_close(seen[2][0], torch.full((1, 1, 8, 12), 76 / 255))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertEqual(sha256_file(self.checkpoint), checkpoint_hash)

    def test_threshold_tie_and_fixed_nondefault_threshold(self):
        model, preprocessing, payload = load_checkpoint(self.checkpoint)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        for threshold, label in ((0.0, 1), (0.5, 1), (0.7, 0), (1.0, 0)):
            with (
                self.subTest(threshold=threshold),
                patch(
                    "thermal_presence.serve.load_checkpoint",
                    return_value=(model, preprocessing, payload),
                ),
                TestClient(create_app(replace(self.config, threshold=threshold))) as client,
            ):
                response = client.post(
                    "/predict", content=image_bytes(), headers={"Content-Type": "image/png"}
                )
                self.assertEqual(
                    response.json(),
                    {
                        "probability": 0.5,
                        "label": label,
                        "threshold": threshold,
                    },
                )

    def test_invalid_requests_do_not_break_health_or_later_predictions(self):
        with TestClient(create_app(self.config)) as client:
            for body, media, status in (
                (b"", "image/png", 400),
                (b"broken", "image/png", 400),
                (image_bytes()[:45], "image/png", 400),
                (b"{}", "application/json", 415),
                (image_bytes(), "", 415),
                (image_bytes(), "image/jpeg", 415),
            ):
                with self.subTest(body=body[:10], media=media):
                    response = client.post(
                        "/predict", content=body, headers={"Content-Type": media}
                    )
                    self.assertEqual(response.status_code, status)
                    self.assertIn("detail", response.json())
            self.assertEqual(client.get("/predict").status_code, 405)
            self.assertEqual(client.get("/missing").status_code, 404)
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(
                client.post(
                    "/predict", content=image_bytes(), headers={"Content-Type": "image/png"}
                ).status_code,
                200,
            )

    def test_body_and_decoded_pixel_limits(self):
        body = image_bytes()
        for changes in ({"max_request_bytes": len(body) - 1}, {"max_image_pixels": 44}):
            with (
                self.subTest(changes=changes),
                TestClient(create_app(replace(self.config, **changes))) as client,
            ):
                response = client.post(
                    "/predict", content=body, headers={"Content-Type": "image/png"}
                )
                self.assertEqual(response.status_code, 413)
        with TestClient(create_app(replace(self.config, max_request_bytes=len(body)))) as client:
            self.assertEqual(
                client.post(
                    "/predict", content=body, headers={"Content-Type": "image/png"}
                ).status_code,
                200,
            )

    def test_chunked_body_limit_without_content_length(self):
        app = create_app(replace(self.config, max_request_bytes=4))

        async def request():
            messages = iter(
                [
                    {"type": "http.request", "body": b"abc", "more_body": True},
                    {"type": "http.request", "body": b"def", "more_body": False},
                ]
            )
            sent = []

            async def receive():
                return next(messages)

            async def send(message):
                sent.append(message)

            async with app.router.lifespan_context(app):
                await app(
                    {
                        "type": "http",
                        "asgi": {"version": "3.0"},
                        "http_version": "1.1",
                        "method": "POST",
                        "scheme": "http",
                        "path": "/predict",
                        "query_string": b"",
                        "headers": [(b"content-type", b"image/png")],
                        "client": ("127.0.0.1", 1234),
                        "server": ("test", 80),
                    },
                    receive,
                    send,
                )
            self.assertEqual(sent[0]["status"], 413)

        asyncio.run(request())

    def test_no_readiness_without_lifespan_and_after_shutdown(self):
        app = create_app(self.config)
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
        client = TestClient(app)
        self.addCleanup(client.close)
        self.assertEqual(client.get("/health").status_code, 503)
        self.assertEqual(client.post("/predict", content=image_bytes()).status_code, 503)

    def test_missing_corrupt_or_unusable_checkpoint_fails_startup(self):
        self.checkpoint.unlink()
        with self.assertRaises(FileNotFoundError), TestClient(create_app(self.config)):
            pass
        self.checkpoint.write_bytes(b"not a checkpoint")
        with self.assertRaises(pickle.UnpicklingError), TestClient(create_app(self.config)):
            pass
        for model in (nn.Identity(), nn.Linear(12, 1)):
            with (
                self.subTest(model=model),
                patch(
                    "thermal_presence.serve.load_checkpoint",
                    return_value=(model, Preprocessing(height=8, width=12), {}),
                ),
                self.assertRaisesRegex(ValueError, "finite"),
                TestClient(create_app(self.config)),
            ):
                pass
        model = PresenceModel(ModelConfig(channels=2))
        with torch.no_grad():
            next(model.parameters()).fill_(math.nan)
        with (
            patch(
                "thermal_presence.serve.load_checkpoint",
                return_value=(model.eval(), Preprocessing(height=8, width=12), {}),
            ),
            self.assertRaisesRegex(ValueError, "finite"),
            TestClient(create_app(self.config)),
        ):
            pass

    def test_invalid_configuration(self):
        for threshold in (-0.1, 1.1, math.nan, math.inf):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                replace(self.config, threshold=threshold)
        for changes in ({"max_request_bytes": 0}, {"max_image_pixels": -1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.config, **changes)

    def test_cli_serves_repeated_http_requests_and_stops_cleanly(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "thermal_presence.serve",
                "--checkpoint",
                str(self.checkpoint),
                "--port",
                str(port),
                "--threshold",
                "0.7",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 15
            while True:
                if process.poll() is not None:
                    self.fail(f"Server exited during startup: {process.communicate()[1]}")
                try:
                    with urllib.request.urlopen(f"{base}/health", timeout=1) as response:
                        self.assertEqual(response.status, 200)
                    break
                except (urllib.error.URLError, TimeoutError):
                    if time.monotonic() >= deadline:
                        self.fail("Server did not become ready")
                    time.sleep(0.05)
            results = []
            for _ in range(2):
                request = urllib.request.Request(
                    f"{base}/predict", data=image_bytes(), headers={"Content-Type": "image/png"}
                )
                with urllib.request.urlopen(request, timeout=5) as response:
                    results.append(json.load(response))
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0]["threshold"], 0.7)
            self.assertEqual(results[0]["label"], int(results[0]["probability"] >= 0.7))
        finally:
            process.terminate()
            try:
                _, errors = process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
        self.assertIn(process.returncode, (0, -signal.SIGTERM), errors)
        self.assertIn("Application shutdown complete", errors)
