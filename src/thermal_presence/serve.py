"""Persistent CPU inference using a trusted checkpoint and its saved preprocessing."""

import argparse
import io
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from thermal_presence.checkpoint import load_checkpoint
from thermal_presence.evaluate import validate_threshold


@dataclass(frozen=True)
class ServingConfig:
    checkpoint: Path
    threshold: float = 0.5
    max_request_bytes: int = 5 * 1024 * 1024
    max_image_pixels: int = 16_000_000

    def __post_init__(self) -> None:
        validate_threshold(self.threshold)
        if self.max_request_bytes < 1 or self.max_image_pixels < 1:
            raise ValueError("Request byte and image pixel limits must be positive")


class Prediction(BaseModel):
    probability: float
    label: int
    threshold: float


class Predictor:
    def __init__(self, config: ServingConfig) -> None:
        self.config = config
        torch.set_num_threads(1)
        self.model, self.preprocessing, _ = load_checkpoint(config.checkpoint)
        self._lock = threading.Lock()
        # Fail startup before readiness if the saved model cannot perform inference.
        self._probability(torch.zeros(1, 1, self.preprocessing.height, self.preprocessing.width))

    @torch.inference_mode()
    def _probability(self, inputs: torch.Tensor) -> float:
        with self._lock:
            logits = self.model(inputs)
        if logits.shape != (1, 1) or not torch.isfinite(logits).all():
            raise ValueError("Expected one finite [1,1] logit")
        return logits.sigmoid().item()

    def predict(self, body: bytes, content_type: str) -> Prediction:
        try:
            with Image.open(io.BytesIO(body), formats=["PNG", "JPEG"]) as image:
                if image.width * image.height > self.config.max_image_pixels:
                    raise HTTPException(413, "Image exceeds the decoded pixel limit")
                if image.format != {"image/png": "PNG", "image/jpeg": "JPEG"}[content_type]:
                    raise HTTPException(415, "Image format does not match Content-Type")
                if getattr(image, "n_frames", 1) != 1:
                    raise HTTPException(400, "Send a single image, not an animation")
                inputs = self.preprocessing(image).unsqueeze(0)
        except Image.DecompressionBombError as error:
            raise HTTPException(413, "Image exceeds the decoded pixel limit") from error
        except (UnidentifiedImageError, OSError, ValueError) as error:
            raise HTTPException(400, "Invalid or incomplete PNG/JPEG image") from error
        probability = self._probability(inputs)
        return Prediction(
            probability=probability,
            label=int(probability >= self.config.threshold),
            threshold=self.config.threshold,
        )


def create_app(config: ServingConfig) -> FastAPI:
    predictor: Predictor | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal predictor
        predictor = Predictor(config)
        try:
            yield
        finally:
            predictor = None

    app = FastAPI(title="Thermal presence inference", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        if predictor is None:
            raise HTTPException(503, "Model is not ready")
        return {"status": "ready", "device": "cpu"}

    @app.post(
        "/predict",
        response_model=Prediction,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    media: {"schema": {"type": "string", "format": "binary"}}
                    for media in ("image/png", "image/jpeg")
                },
            }
        },
    )
    async def predict(request: Request) -> Prediction:
        if predictor is None:
            raise HTTPException(503, "Model is not ready")
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type not in ("image/png", "image/jpeg"):
            raise HTTPException(415, "Content-Type must be image/png or image/jpeg")
        body = bytearray()
        # Bound streamed bodies too; do not trust or require Content-Length.
        async for chunk in request.stream():
            if len(body) + len(chunk) > config.max_request_bytes:
                raise HTTPException(413, "Request exceeds the byte limit")
            body.extend(chunk)
        if not body:
            raise HTTPException(400, "Image body is empty")
        return await run_in_threadpool(predictor.predict, bytes(body), content_type)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/models/best.pt"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fixed probability threshold, selected using validation only",
    )
    parser.add_argument("--max-request-bytes", type=int, default=5 * 1024 * 1024)
    parser.add_argument("--max-image-pixels", type=int, default=16_000_000)
    args = parser.parse_args()
    config = ServingConfig(
        args.checkpoint, args.threshold, args.max_request_bytes, args.max_image_pixels
    )
    uvicorn.run(create_app(config), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
