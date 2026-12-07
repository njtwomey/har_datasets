"""Fluctuation scaling: how a signal's variability grows with the time scale it is measured over.

* Detrended fluctuation analysis (Peng et al., 1995), as in heart-rate analysis: the centred window is integrated
  and cut into boxes of ``n`` samples; a line is fitted in each box, and the root mean square of what is left
  grows as ``n ** alpha``. Alpha is about 0.5 for white noise, 1 for 1/f noise and 1.5 for a random walk.
  ``dfa_alpha1`` fits short boxes (4 to 16 samples by default, like heart rate's beats) and ``dfa_alpha2`` long
  ones (16 to 64, at most half the window).
* The Hurst exponent from the rescaled range (Hurst, 1951): the range of the integrated, centred signal over its
  standard deviation, in blocks of each length, grows as ``length ** H``. H is about 0.5 for white noise (above it on
  short windows: the classic estimate is biased upwards), above 0.5 for persistent and below for anti-persistent
  signals.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from har_datasets.core.types import FloatArray, IntArray
from har_datasets.features._dynamics import log_slope
from har_datasets.features.base import PerChannelFeatures

_EPS = 1e-12

#: every measure of :class:`FluctuationFeatures`, in its default order
FLUCTUATION_FEATURES: tuple[str, ...] = ("dfa_alpha1", "dfa_alpha2", "hurst_exponent")


def dfa_fluctuation(X: FloatArray, scales: Sequence[int]) -> FloatArray:
    """Detrended fluctuation ``F(n)`` along the last axis for each box size ``n`` in ``scales``: ``(..., len(scales))``.

    Boxes are cut from both ends of the integrated series, so the samples a box size does not divide are used too.
    """
    profile = np.cumsum(X - X.mean(axis=-1, keepdims=True), axis=-1)
    t_len, lead = profile.shape[-1], profile.shape[:-1]
    out = []
    for n in scales:
        k = t_len // n
        boxes = np.concatenate(
            [profile[..., : k * n].reshape(*lead, k, n), profile[..., t_len - k * n :].reshape(*lead, k, n)], axis=-2
        )
        t = np.arange(n) - (n - 1) / 2
        centred = boxes - boxes.mean(axis=-1, keepdims=True)
        slope = (centred * t).sum(axis=-1) / (t**2).sum()
        residual = centred - slope[..., None] * t
        out.append(np.sqrt((residual**2).mean(axis=(-1, -2))))
    return np.stack(out, axis=-1)


def dfa_alpha(X: FloatArray, scales: Sequence[int]) -> FloatArray:
    """The DFA exponent along the last axis: the slope of ``log F(n)`` on ``log n`` over ``scales`` (0 for a constant).

    Example:
        >>> rng = np.random.default_rng(0)
        >>> noise, walk = rng.standard_normal((2, 50, 512))
        >>> scales = range(4, 65)
        >>> a, b = dfa_alpha(noise, scales).mean(), dfa_alpha(walk.cumsum(axis=1), scales).mean()
        >>> bool(0.4 < a < 0.6 and 1.4 < b < 1.6)
        True
    """
    return log_slope(np.asarray(scales, dtype=np.float64), dfa_fluctuation(X, scales))


def rescaled_range(X: FloatArray, sizes: Sequence[int]) -> FloatArray:
    """Mean rescaled range ``R/S`` of the blocks of each length in ``sizes`` along the last axis: ``(..., len(sizes))``.

    A block with no variation has no range and counts as 0.
    """
    t_len, lead = X.shape[-1], X.shape[:-1]
    out = []
    for n in sizes:
        k = t_len // n
        centred = X[..., : k * n].reshape(*lead, k, n)
        centred = centred - centred.mean(axis=-1, keepdims=True)
        walk = np.cumsum(centred, axis=-1)  # ends at zero, so its range includes the start
        spread = walk.max(axis=-1) - walk.min(axis=-1)
        sd = centred.std(axis=-1)
        out.append(np.where(sd > _EPS, spread / np.where(sd > _EPS, sd, 1.0), 0.0).mean(axis=-1))
    return np.stack(out, axis=-1)


def hurst_exponent(X: FloatArray, sizes: Sequence[int]) -> FloatArray:
    """The Hurst exponent along the last axis: the slope of ``log R/S`` on ``log n`` over ``sizes`` (a constant: 0)."""
    return log_slope(np.asarray(sizes, dtype=np.float64), rescaled_range(X, sizes))


def _span(lo: int, hi: int, every: bool) -> IntArray:
    """The box sizes from ``lo`` to ``hi``: every integer, or eight spaced evenly on a log scale."""
    if every:
        return np.arange(lo, hi + 1)
    return np.unique(np.round(np.geomspace(lo, hi, 8)).astype(np.intp))


class FluctuationFeatures(PerChannelFeatures):
    """Per-channel fluctuation scaling exponents: detrended fluctuation analysis and the Hurst exponent.

    Box sizes are in samples, as heart-rate analysis gives them in beats. DFA uses every size in each range, the
    rescaled range eight sizes spaced on a log scale; every range is capped at half the window, so that there are at
    least two boxes.

    Args:
        features: Names from :data:`FLUCTUATION_FEATURES`; all by default.
        short: Smallest and largest box (samples) of ``dfa_alpha1``.
        long: Smallest and largest box (samples) of ``dfa_alpha2``.
        rescaled: Shortest and longest block (samples) of ``hurst_exponent``.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.

    Example:
        >>> x = np.random.default_rng(0).standard_normal((3, 2, 128))
        >>> FluctuationFeatures().fit_transform(x).shape
        (3, 6)
    """

    def __init__(
        self,
        features: Sequence[str] | None = None,
        short: tuple[int, int] = (4, 16),
        long: tuple[int, int] = (16, 64),
        rescaled: tuple[int, int] = (8, 64),
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.features = features
        self.short = short
        self.long = long
        self.rescaled = rescaled
        self.channel_names = channel_names

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Record the input shape and check that the windows fit two box sizes of every selected exponent.

        Raises:
            ValueError: If a range has fewer than two sizes on these windows.
        """
        super().fit(X, y)
        for name in self._selected():
            lo, hi = self._range(name)
            if hi - lo < 1:
                raise ValueError(
                    f"{name} needs at least two box sizes from {lo}, but windows of {self.n_timesteps_} samples allow "
                    f"at most {hi}: use longer windows, another range, or leave {name} out (features=[...])"
                )
        return self

    def _range(self, name: str) -> tuple[int, int]:
        """The box sizes ``name`` uses on the fitted windows: ``(smallest, largest)``."""
        lo, hi, cap = {
            "dfa_alpha1": (*self.short, self.n_timesteps_ // 2),
            "dfa_alpha2": (*self.long, self.n_timesteps_ // 2),
            "hurst_exponent": (*self.rescaled, self.n_timesteps_ // 2),
        }[name]
        return max(int(lo), 2), min(int(hi), cap)

    def _selected(self) -> list[str]:
        names = list(self.features) if self.features is not None else list(FLUCTUATION_FEATURES)
        unknown = sorted(set(names) - set(FLUCTUATION_FEATURES))
        if unknown:
            raise ValueError(f"Unknown fluctuation features {unknown}; available: {list(FLUCTUATION_FEATURES)}")
        return names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        columns = []
        for name in self._selected():
            lo, hi = self._range(name)
            if name == "hurst_exponent":
                columns.append(hurst_exponent(X, _span(lo, hi, every=False).tolist()))
            else:
                columns.append(dfa_alpha(X, _span(lo, hi, every=True).tolist()))
        return np.stack(columns, axis=2)

    def _statistic_names(self) -> list[str]:
        return self._selected()
