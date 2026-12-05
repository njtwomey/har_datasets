"""Shared machinery for feature extractors operating on windowed data.

Every extractor is a scikit-learn transformer that accepts windows shaped
``(n_windows, n_channels, n_timesteps)`` and returns a 2D feature matrix, so extractors compose with
:class:`sklearn.pipeline.Pipeline` and :class:`sklearn.pipeline.FeatureUnion`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import Tags

from har_datasets.core.types import FloatArray, StrArray


def check_windows(X: ArrayLike) -> FloatArray:
    """Validate and convert windows to a float64 array of shape ``(n_windows, n_channels, n_timesteps)``.

    Args:
        X: Array-like of windows.

    Returns:
        The windows as a float64 array.

    Raises:
        ValueError: If ``X`` is not three-dimensional.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected windows shaped (n_windows, n_channels, n_timesteps), got {arr.shape}")
    return arr


class WindowFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Base class for window feature extractors.

    Subclasses implement :meth:`_compute` (returning a 2D matrix) and :meth:`_feature_names`.
    Channel names, if given, are used in :meth:`get_feature_names_out`; otherwise ``ch0``, ``ch1``, ...

    Attributes:
        n_channels_: Number of channels seen during :meth:`fit`.
        n_timesteps_: Window length seen during :meth:`fit`.
    """

    channel_names: Sequence[str] | None
    n_channels_: int
    n_timesteps_: int

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Record the input shape.

        Args:
            X: Windows shaped ``(n_windows, n_channels, n_timesteps)``.
            y: Ignored.

        Returns:
            The fitted transformer.
        """
        arr = check_windows(X)
        self.n_channels_, self.n_timesteps_ = int(arr.shape[1]), int(arr.shape[2])
        if self.channel_names is not None and len(self.channel_names) != self.n_channels_:
            raise ValueError(f"{len(self.channel_names)} channel names given for {self.n_channels_} channels")
        return self

    def transform(self, X: ArrayLike) -> FloatArray:
        """Compute features.

        Args:
            X: Windows shaped ``(n_windows, n_channels, n_timesteps)``.

        Returns:
            Feature matrix shaped ``(n_windows, n_features)`` with non-finite values replaced by 0.
        """
        arr = check_windows(X)
        if arr.shape[1] != self.n_channels_:
            raise ValueError(f"Fitted on {self.n_channels_} channels, got {arr.shape[1]}")
        out = self._compute(arr)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> StrArray:
        """Names of the output features.

        Args:
            input_features: Ignored; present for scikit-learn API compatibility.

        Returns:
            One name per output column.
        """
        return np.asarray(self._feature_names(), dtype=str)

    def channel_labels(self) -> list[str]:
        """Return the channel names used in feature names."""
        if self.channel_names is not None:
            return list(self.channel_names)
        return [f"ch{i}" for i in range(self.n_channels_)]

    def _compute(self, X: FloatArray) -> FloatArray:
        raise NotImplementedError

    def _feature_names(self) -> list[str]:
        raise NotImplementedError

    def __sklearn_tags__(self) -> Tags:
        """Declare that 3D input is accepted."""
        tags: Tags = super().__sklearn_tags__()
        tags.input_tags.three_d_array = True
        return tags


class PerChannelFeatures(WindowFeatures):
    """Extractors computing the same ``k`` statistics independently for every channel.

    Subclasses implement :meth:`_per_channel` returning ``(n_windows, n_channels, k)`` and
    :meth:`_statistic_names` returning the ``k`` statistic names. Output columns are channel-major.
    """

    def _per_channel(self, X: FloatArray) -> FloatArray:
        raise NotImplementedError

    def _statistic_names(self) -> list[str]:
        raise NotImplementedError

    def _compute(self, X: FloatArray) -> FloatArray:
        feats = self._per_channel(X)
        return feats.reshape(feats.shape[0], -1)

    def _feature_names(self) -> list[str]:
        return [f"{ch}__{name}" for ch in self.channel_labels() for name in self._statistic_names()]
