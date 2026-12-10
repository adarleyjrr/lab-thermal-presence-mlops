"""Small CNN backbone and configurable presence classification model."""

from dataclasses import dataclass
from importlib import import_module

from torch import Tensor, nn


def build_backbone(channels: int) -> nn.Module:
    """Build two convolution-SiLU-pooling stages with registered layers.

    Input: float32 grayscale [B, 1, H, W], scaled to [0, 1].
    Output: ONE float feature tensor [B, channels, H', W'], H'/W' > 0.
    Supports different batch sizes and input sizes with H/W >= 4. Pooling
    reduces each spatial dimension by a factor of four, rounding down.
    PresenceModel passes the spatial feature map to PresenceHead(nc=1, ch=channels).

    Contract test: tests/test_training.py::BackboneTests.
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
                f"Could not import PresenceHead at {config.head}; check --head module:ClassName. "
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
