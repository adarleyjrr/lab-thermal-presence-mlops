"""Backbone exercise and the adapter for your separately supplied PresenceHead."""

from dataclasses import dataclass
from importlib import import_module

from torch import Tensor, nn


def build_backbone(channels: int) -> nn.Module:
    """EXERCISE 1: return your CNN, with all layers registered at construction.

    Input: float32 grayscale [B, 1, H, W], scaled to [0, 1].
    Output: ONE float feature tensor [B, channels, H', W'], H'/W' > 0.
    Support different batch sizes and input sizes, including 32x48 and 64x96.
    Keep spatial features: no classification layer, sigmoid, or final flatten.
    Build layers here (e.g. return nn.Sequential); never create layers in forward.
    This is the only backbone function you need to implement. The wrapper below
    passes its feature map directly to PresenceHead(nc=1, ch=channels).

    Contract test: exercises/test_training.py::BackboneExercise.
    """
    return nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),
        nn.SiLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(8, channels, kernel_size=3, stride=1, padding=1),
        nn.SiLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


@dataclass(frozen=True)
class ModelConfig:
    channels: int = 16
    head: str = "thermal_presence.presence_head:PresenceHead"
    nc: int = 1

    def __post_init__(self) -> None:
        if self.channels < 1 or self.nc != 1:
            raise ValueError("Positive channels and nc=1 are required")


class PresenceModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        module_name, separator, class_name = config.head.partition(":")
        if not separator:
            raise ValueError("Head must be an import path module:ClassName")
        try:
            head_type = getattr(import_module(module_name), class_name)
        except (ImportError, AttributeError) as error:
            raise ImportError(
                f"Supply PresenceHead at {config.head}, or use --head module:PresenceHead. "
                "It must accept nc=1, ch=C and return raw [B,1] logits in train AND eval."
            ) from error
        self.backbone = build_backbone(config.channels)
        self.head = head_type(nc=config.nc, ch=config.channels)
        if not isinstance(self.head, nn.Module):
            raise TypeError("PresenceHead must be a torch.nn.Module")

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != 1:
            raise ValueError("Expected grayscale [B,1,H,W] inputs")
        features = self.backbone(inputs)
        if (
            not isinstance(features, Tensor)
            or features.ndim != 4
            or (
                features.shape[:2] != (inputs.shape[0], self.config.channels)
                or min(features.shape[2:]) < 1
            )
        ):
            raise ValueError("Backbone must return one [B,C,H',W'] feature map")
        logits = self.head(features)
        if not isinstance(logits, Tensor) or logits.shape != (inputs.shape[0], 1):
            raise ValueError("PresenceHead must return raw [B,1] logits in train and eval")
        return logits
