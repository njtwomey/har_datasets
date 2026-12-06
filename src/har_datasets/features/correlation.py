"""Cross-channel correlation features."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from har_datasets.core.channels import split_channel
from har_datasets.core.types import FloatArray
from har_datasets.features.base import WindowFeatures


class CorrelationFeatures(WindowFeatures):
    """Pearson correlation between pairs of channels within each window.

    Args:
        scope: ``"all"`` for every channel pair, or ``"sensor"`` for pairs within the same
            ``<placement>.<modality>`` (requires ``channel_names``; typically the x/y/z axes of one sensor).
        channel_names: Channel names (``<placement>.<modality>.<axis>``); required for ``scope="sensor"``.
    """

    def __init__(self, scope: Literal["all", "sensor"] = "all", channel_names: Sequence[str] | None = None) -> None:
        self.scope = scope
        self.channel_names = channel_names

    def _pairs(self) -> list[tuple[int, int]]:
        c = self.n_channels_
        pairs = [(i, j) for i in range(c) for j in range(i + 1, c)]
        if self.scope == "all":
            return pairs
        if self.channel_names is None:
            raise ValueError("scope='sensor' requires channel_names")
        sensor = [split_channel(name)[0] for name in self.channel_names]
        return [(i, j) for i, j in pairs if sensor[i] == sensor[j]]

    def _compute(self, X: FloatArray) -> FloatArray:
        pairs = self._pairs()
        if not pairs:
            return np.zeros((X.shape[0], 0))
        z = X - X.mean(axis=2, keepdims=True)
        norm = np.sqrt((z**2).sum(axis=2))
        z /= np.where(norm > 1e-12, norm, 1.0)[..., None]
        # one (channels x channels) Gram matrix per window; indexing z by pair instead would materialise
        # (n_windows, n_pairs, n_timesteps) twice, which grows with the square of the channel count
        i, j = np.array(pairs).T
        out: FloatArray = np.matmul(z, z.transpose(0, 2, 1))[:, i, j]
        return out

    def _feature_names(self) -> list[str]:
        names = self.channel_labels()
        return [f"corr__{names[i]}__{names[j]}" for i, j in self._pairs()]
