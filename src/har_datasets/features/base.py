"""Shared machinery for feature extractors operating on windowed data.

Every extractor is a scikit-learn transformer that accepts windows shaped
``(n_windows, n_channels, n_timesteps)`` and returns a 2D feature matrix, so extractors compose with
:class:`sklearn.pipeline.Pipeline` and :class:`sklearn.pipeline.FeatureUnion`.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import ClassVar, Self

import numpy as np
from joblib import effective_n_jobs
from joblib.parallel import get_active_backend
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import Tags

from har_datasets.core.types import FloatArray, StrArray


def _as_3d(X: ArrayLike) -> np.ndarray:
    """``X`` as an array (without copying an existing array or changing its dtype), checked to be 3D."""
    arr = np.asarray(X)
    if arr.ndim != 3:
        raise ValueError(f"Expected windows shaped (n_windows, n_channels, n_timesteps), got {arr.shape}")
    return arr


def workers(n_jobs: int | None, tasks: int) -> int:
    """How many workers to run ``tasks`` with: ``n_jobs`` (joblib semantics), at most one per task.

    None means every core (or what an enclosing :func:`joblib.parallel_config` sets). Inside a joblib worker (a fold
    evaluated in parallel, or a batch of features) it is always one: the enclosing level already keeps the cores busy,
    and more workers would only fight over them.

    Example:
        >>> workers(4, tasks=2), workers(1, tasks=10)
        (2, 1)
    """
    backend, configured = get_active_backend()
    if getattr(backend, "nesting_level", 0) > 0:
        return 1
    if n_jobs is None:
        n_jobs = configured if configured is not None else -1
    return max(1, min(int(effective_n_jobs(n_jobs)), tasks))


def check_windows(X: ArrayLike) -> FloatArray:
    """Validate and convert windows to a float64 array of shape ``(n_windows, n_channels, n_timesteps)``.

    Args:
        X: Array-like of windows.

    Returns:
        The windows as a float64 array.

    Raises:
        ValueError: If ``X`` is not three-dimensional.
    """
    return np.asarray(_as_3d(X), dtype=np.float64)


class WindowFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Base class for window feature extractors.

    Subclasses implement :meth:`_compute` (returning a 2D matrix) and :meth:`_feature_names`.
    Channel names, if given, are used in :meth:`get_feature_names_out`; otherwise ``ch0``, ``ch1``, ...

    Features are computed independently for every window, so :meth:`transform` passes the windows to
    :meth:`_compute` in batches of at most :attr:`chunk_bytes` (as float64). Extractors build temporaries
    several times the size of their input, so this bounds peak memory on large window sets without changing
    the output.

    Attributes:
        chunk_bytes: Upper bound on the float64 size of one batch of windows (``None``: a single batch).
            A class attribute rather than a parameter, so it is not part of the estimator's parameters.
        holds_gil: Whether the work is mostly Python code run per window (holding the GIL), so that batches computed
            in parallel need processes rather than threads (see :func:`~har_datasets.features.compute_features`).
        execution_params: Parameters that change how the features are computed, never what (such as ``n_jobs``):
            left out of cache keys.
        n_channels_: Number of channels seen during :meth:`fit`.
        n_timesteps_: Window length seen during :meth:`fit`.
    """

    chunk_bytes: ClassVar[int | None] = 16 * 2**20
    holds_gil: ClassVar[bool] = False
    execution_params: ClassVar[frozenset[str]] = frozenset()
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
        arr = _as_3d(X)  # only the shape is needed: no float64 copy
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

        Raises:
            ValueError: If the windows do not have the channel count and length seen by :meth:`fit`.

        Warns:
            UserWarning: With the count, when features are not finite (and were replaced by 0). Non-finite input
                (NaN or inf in the windows) is the usual cause.
        """
        arr = _as_3d(X)
        if arr.shape[1:] != (self.n_channels_, self.n_timesteps_):
            raise ValueError(
                f"Fitted on windows of {self.n_channels_} channels x {self.n_timesteps_} samples, "
                f"got {arr.shape[1]} x {arr.shape[2]}"
            )
        n = int(arr.shape[0])
        if n == 0:
            return np.zeros((0, len(self._feature_names())))
        size = self._chunk_windows(arr.shape[1], arr.shape[2])
        out: FloatArray | None = None
        for start in range(0, n, size):
            # converting one batch at a time also avoids a float64 copy of all windows
            part = self._compute(np.asarray(arr[start : start + size], dtype=np.float64))
            if out is None:
                out = np.empty((n, part.shape[1]), dtype=part.dtype)
            out[start : start + size] = part
        assert out is not None
        bad = ~np.isfinite(out)
        if bad.any():
            warnings.warn(
                f"{type(self).__name__}: {int(bad.sum())} non-finite feature values in {int(bad.any(axis=1).sum())} "
                f"of {n} windows, replaced by 0. Non-finite input is the usual cause: fill gaps in the sessions "
                "with interpolate_missing (the Interpolate step) before windowing",
                UserWarning,
                stacklevel=2,
            )
            out[bad] = 0.0
        return out

    def _chunk_windows(self, n_channels: int, n_timesteps: int) -> int:
        """Number of windows per batch passed to :meth:`_compute`."""
        if self.chunk_bytes is None:
            return 2**62
        return max(1, self.chunk_bytes // max(1, n_channels * n_timesteps * 8))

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
