"""Empirical cumulative distribution function (ECDF) representation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures


class ECDFFeatures(PerChannelFeatures):
    """Per-channel quantiles at evenly spaced probabilities plus the mean (Hammerla et al., 2013).

    Args:
        n_components: Number of quantiles (including min and max).
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(self, n_components: int = 15, channel_names: Sequence[str] | None = None) -> None:
        self.n_components = n_components
        self.channel_names = channel_names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        q = np.quantile(X, np.linspace(0, 1, self.n_components), axis=2).transpose(1, 2, 0)
        return np.concatenate([q, X.mean(axis=2, keepdims=True)], axis=2)

    def _statistic_names(self) -> list[str]:
        return [*(f"ecdf{i}" for i in range(self.n_components)), "mean"]
