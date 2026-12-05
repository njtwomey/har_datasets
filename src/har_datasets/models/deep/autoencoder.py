"""A 1D convolutional autoencoder as a learned feature extractor (scikit-learn transformer).

The encoder compresses each standardised window to a short code; :meth:`ConvAutoencoderFeatures.transform`
returns that code. Training is unsupervised (reconstruction error), so the code describes movement, not
labels. Fit it per outer fold with :func:`har_datasets.fit_features`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
import torch
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import Tags
from torch import nn
from torch.nn import functional as F

from har_datasets.core.types import FloatArray, StrArray
from har_datasets.features.base import check_windows
from har_datasets.logging import logger
from har_datasets.models.deep.estimator import default_accelerator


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


class ConvAutoencoderFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """The code of a 1D convolutional autoencoder trained to reconstruct the (standardised) training windows.

    Args:
        code: Code size (number of output features).
        width: Channels of the first conv block (later blocks have twice as many).
        epochs: Training epochs.
        batch_size: Mini-batch size.
        lr: Peak learning rate (AdamW, one-cycle schedule).
        weight_decay: AdamW weight decay.
        device: Torch device for training (default: cuda, mps or cpu, whichever is available). The fitted
            network is moved to the CPU, so it pickles and transforms anywhere.
        random_state: Seed for initialisation and shuffling.
        fs: Unused; accepted for a uniform extractor interface.
        channel_names: Unused; accepted for a uniform extractor interface.

    Attributes:
        mean_, scale_: Per-channel standardisation from the training windows, shaped ``(channels, 1)``.
        net_: The trained :class:`ConvAutoencoder` (on the CPU, in eval mode).
        loss_curve_: Mean reconstruction error (standardised units, MSE) per epoch.
    """

    def __init__(
        self,
        code: int = 64,
        width: int = 16,
        epochs: int = 10,
        batch_size: int = 256,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        device: str | None = None,
        random_state: int = 0,
        fs: float | None = None,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.code = code
        self.width = width
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = device
        self.random_state = random_state
        self.fs = fs
        self.channel_names = channel_names

    def __sklearn_tags__(self) -> Tags:
        """Declare that 3D input is accepted."""
        tags: Tags = super().__sklearn_tags__()
        tags.input_tags.three_d_array = True
        return tags

    def _standardise(self, X: ArrayLike) -> torch.Tensor:
        arr = check_windows(X)
        return torch.from_numpy(((arr - self.mean_) / self.scale_).astype(np.float32))

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Train the autoencoder on the windows (labels are ignored)."""
        arr = check_windows(X)
        self.mean_ = arr.mean(axis=(0, 2))[:, None]
        self.scale_ = arr.std(axis=(0, 2))[:, None] + 1e-8
        data = self._standardise(arr)
        n = len(data)
        torch.manual_seed(self.random_state)
        generator = torch.Generator().manual_seed(self.random_state)
        device = torch.device(self.device or default_accelerator())
        net = ConvAutoencoder(arr.shape[1], arr.shape[2], self.width, self.code).to(device)
        optimiser = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = self.epochs * -(-n // self.batch_size)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=self.lr, total_steps=max(steps, 1))
        self.loss_curve_: list[float] = []
        net.train()
        for epoch in range(self.epochs):
            total = torch.zeros((), device=device)
            for idx in torch.split(torch.randperm(n, generator=generator), self.batch_size):
                batch = data[idx].to(device)
                loss = F.mse_loss(net(batch), batch)
                optimiser.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                optimiser.step()
                schedule.step()
                total += loss.detach() * len(idx)
            self.loss_curve_.append(float(total) / n)
            logger.debug("autoencoder epoch {}: reconstruction mse {:.4f}", epoch, self.loss_curve_[-1])
        self.net_ = net.cpu().eval()
        return self

    def _apply(self, X: ArrayLike, encode: bool) -> FloatArray:
        data = self._standardise(X)
        with torch.no_grad():
            parts = [(self.net_.encode(b) if encode else self.net_(b)).numpy() for b in torch.split(data, 1024)]
        if not parts:
            return np.empty((0, self.code) if encode else tuple(data.shape))
        out: FloatArray = np.concatenate(parts).astype(np.float64)
        return out

    def transform(self, X: ArrayLike) -> FloatArray:
        """The code of every window: ``(n_windows, code)``."""
        return self._apply(X, encode=True)

    def reconstruct(self, X: ArrayLike) -> FloatArray:
        """Windows decoded from their codes, in the original units."""
        rebuilt: FloatArray = self._apply(X, encode=False) * self.scale_ + self.mean_
        return rebuilt

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> StrArray:
        """``code00``, ``code01``, ..."""
        return np.asarray([f"code{k:02d}" for k in range(self.code)], dtype=str)
