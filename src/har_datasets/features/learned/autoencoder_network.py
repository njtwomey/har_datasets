"""The network of :class:`~har_datasets.features.learned.ConvAutoencoderFeatures` (needs PyTorch, the ``torch`` extra).

Kept apart from the extractor so that ``har_datasets.features`` imports without torch: this module is imported only
when an autoencoder is trained or applied.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvAutoencoder(nn.Module):
    """Three strided conv blocks -> linear code -> three upsampling conv blocks back to the input shape."""

    def __init__(self, channels: int, length: int, width: int = 16, code: int = 64) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        c = channels
        for w in (width, 2 * width, 2 * width):
            blocks += [nn.Conv1d(c, w, 5, stride=2, padding=2), nn.BatchNorm1d(w), nn.GELU()]
            c = w
        self.encoder = nn.Sequential(*blocks)
        with torch.no_grad():
            self.steps = int(self.encoder(torch.zeros(2, channels, length)).shape[-1])
        self.width = c
        self.to_code = nn.Linear(c * self.steps, code)
        self.from_code = nn.Linear(code, c * self.steps)
        up: list[nn.Module] = []
        for w in (2 * width, width):
            up += [nn.Upsample(scale_factor=2), nn.Conv1d(c, w, 5, padding=2), nn.BatchNorm1d(w), nn.GELU()]
            c = w
        up += [nn.Upsample(size=length), nn.Conv1d(c, channels, 5, padding=2)]
        self.decoder = nn.Sequential(*up)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Codes of a batch of windows: ``(batch, code)``."""
        out: torch.Tensor = self.to_code(self.encoder(x).flatten(1))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruction of a batch of windows."""
        h = self.from_code(self.encode(x)).view(-1, self.width, self.steps)
        out: torch.Tensor = self.decoder(h)
        return out
