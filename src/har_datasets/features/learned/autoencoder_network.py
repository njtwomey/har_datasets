"""The network of :class:`~har_datasets.features.learned.ConvAutoencoderFeatures` (needs PyTorch, the ``torch`` extra).

Kept apart from the extractor so that ``har_datasets.features`` imports without torch: this module is imported only
when an autoencoder is trained or applied.
"""

from __future__ import annotations

from typing import Any

import lightning as L
import torch
from torch import nn
from torch.nn import functional as F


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


class AutoencoderModule(L.LightningModule):
    """Train an autoencoder to reconstruct its input: mean squared error, AdamW and a one-cycle schedule.

    Args:
        net: The autoencoder.
        lr: Peak learning rate.
        weight_decay: AdamW weight decay.

    Logs ``train_loss`` (the epoch's mean reconstruction error).
    """

    def __init__(self, net: nn.Module, lr: float = 3e-3, weight_decay: float = 1e-4) -> None:
        super().__init__()
        self.net = net
        self.lr = lr
        self.weight_decay = weight_decay

    def training_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
        """One optimisation step on a batch of windows."""
        x = batch[0]
        loss = F.mse_loss(self.net(x), x)
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=len(x))
        return loss

    def configure_optimizers(self) -> Any:  # noqa: ANN401 - Lightning's return type is a loose union
        """AdamW with a one-cycle schedule stepped per batch."""
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = max(int(self.trainer.estimated_stepping_batches), 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
