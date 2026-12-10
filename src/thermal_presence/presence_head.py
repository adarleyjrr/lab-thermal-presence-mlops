from torch import Tensor, cat, nn


class PresenceHead(nn.Module):
    """
    Presence-only classification head.

    This head consumes one or many feature maps (e.g., P3/P4/P5), applies global
    pooling, concatenates channels, and predicts per-class image-level presence logits.
    """

    def __init__(self, nc: int = 1, ch: int | list[int] | tuple[int, ...] = ()) -> None:
        super().__init__()
        if isinstance(ch, int):
            ch = [ch]
        if not isinstance(ch, (list, tuple)) or len(ch) == 0:
            raise ValueError(f"PresenceHead expects non-empty channels list, got: {ch}")

        self.nc = int(nc)
        self.in_channels = int(sum(int(c) for c in ch))
        hidden_ch = max(32, self.in_channels // 4)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(self.in_channels, hidden_ch),
            nn.SiLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_ch, self.nc),
        )

    def forward(self, x: Tensor | list[Tensor] | tuple[Tensor, ...]) -> Tensor:
        """Pool each [B, C, H, W] feature map and return raw [B, nc] logits."""
        feats = x if isinstance(x, (list, tuple)) else [x]
        pooled = [self.pool(f).flatten(1) for f in feats]
        feat = cat(pooled, dim=1)
        return self.classifier(feat)
