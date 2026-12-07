"""Symbolic dynamics: a signal coarsened to a few symbols, and the patterns the symbols make.

* Porta's symbolic analysis (Porta et al., 2001), from heart-rate variability: the window's range is cut into
  ``levels`` equal bins, and each word of three successive symbols is classed by its variations: none (``pattern_0v``),
  one (``pattern_1v``), two alike (``pattern_2lv``: a steady rise or fall) or two unlike (``pattern_2uv``: a peak or a
  trough). The features are the shares of the words in each class.
* Lempel-Ziv complexity (Lempel & Ziv, 1976), popular in EEG: the window, as bits above and below its median, is
  parsed into the fewest phrases that each copy an earlier part plus one new bit; the number of phrases, over the
  ``n / log2(n)`` expected of random bits, is near 1 for noise and near 0 for regular signals.
* Fragmentation, after Costa et al. (2017) on heart rate: segments are runs of increments (``x[t + 1] - x[t]``) of
  one sign. ``fragmentation_pss`` is the share of increments not in segments of three or more (zero increments
  count as not), and ``fragmentation_pas`` the share in alternations: four or more non-zero increments whose sign
  flips at every step. Both are high for jittery signals and low for smooth ones. (Costa et al. count NN intervals
  rather than increments.)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from har_datasets.core.types import FloatArray, IntArray
from har_datasets.features._dynamics import runs
from har_datasets.features.base import PerChannelFeatures

#: every measure of :class:`SymbolicFeatures`, in its default order
SYMBOLIC_FEATURES: tuple[str, ...] = (
    "pattern_0v",
    "pattern_1v",
    "pattern_2lv",
    "pattern_2uv",
    "lempel_ziv",
    "fragmentation_pss",
    "fragmentation_pas",
)


def symbols(X: FloatArray, levels: int) -> IntArray:
    """Each sample's bin, ``0..levels - 1``, of ``levels`` equal bins spanning its series' range (a constant: all 0)."""
    lo = X.min(axis=-1, keepdims=True)
    span = X.max(axis=-1, keepdims=True) - lo
    scaled = np.where(span > 0, (X - lo) / np.where(span > 0, span, 1.0), 0.0)
    out: IntArray = np.minimum((scaled * levels).astype(np.intp), levels - 1)
    return out


def porta_patterns(X: FloatArray, levels: int = 6, delay: int = 1) -> FloatArray:
    """Shares of the words of three symbols (``delay`` samples apart) with 0, 1, 2 like and 2 unlike variations.

    Returns:
        ``(..., 4)``, each row summing to one.

    Example:
        >>> porta_patterns(np.array([0.0, 0, 0, 1, 2, 3, 2, 1, 2])).round(3).tolist()
        [0.143, 0.143, 0.429, 0.286]
    """
    s = symbols(X, levels)
    first = s[..., delay : s.shape[-1] - delay] - s[..., : s.shape[-1] - 2 * delay]
    second = s[..., 2 * delay :] - s[..., delay : s.shape[-1] - delay]
    none = (first == 0) & (second == 0)
    one = (first == 0) != (second == 0)
    alike = first * second > 0
    unlike = first * second < 0
    return np.stack([c.mean(axis=-1) for c in (none, one, alike, unlike)], axis=-1)


def lempel_ziv(X: FloatArray) -> FloatArray:
    """Normalised Lempel-Ziv (1976) complexity of each series as bits above its median, along the last axis.

    The number of phrases ``c`` of the Lempel-Ziv parse (counted as in Kaspar & Schuster, 1987), times ``log2(n) / n``.
    Every series is parsed at once, a step of the parse at a time.

    Example:
        >>> bits = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1], dtype=float)
        >>> float(lempel_ziv(bits) * 16 / 4)  # 0 | 001 | 10 | 100 | 1000 | 101
        6.0
    """
    bits = np.median(X, axis=-1, keepdims=True) < X
    lead, n = bits.shape[:-1], bits.shape[-1]
    s = bits.reshape(-1, n)
    count = len(s)
    i = np.zeros(count, dtype=np.intp)  # the pointer into the prefix (0-based)
    c = np.ones(count, dtype=np.intp)  # phrases so far
    u = np.ones(count, dtype=np.intp)  # length of the prefix parsed
    v = np.ones(count, dtype=np.intp)  # length of the current component
    vmax = np.ones(count, dtype=np.intp)
    active = np.flatnonzero(u + v <= n)
    while active.size:
        a = active
        same = s[a, i[a] + v[a] - 1] == s[a, u[a] + v[a] - 1]
        grow, miss = a[same], a[~same]
        v[grow] += 1
        vmax[miss] = np.maximum(v[miss], vmax[miss])
        i[miss] += 1
        done = miss[i[miss] == u[miss]]  # every pointer tried: a new phrase
        c[done] += 1
        u[done] += vmax[done]
        i[done] = 0
        v[miss] = 1
        vmax[done] = 1
        active = a[u[a] + v[a] <= n]
    c += v != 1  # a last phrase that copies an earlier part
    out: FloatArray = (c * math.log2(n) / n).reshape(lead) if n > 1 else np.zeros(lead)
    return out


def fragmentation(X: FloatArray) -> FloatArray:
    """The shares of increments in short segments and in alternations (see the module), along the last axis.

    Returns:
        ``(..., 2)``.

    Example:
        >>> fragmentation(np.array([0.0, 1, 2, 3, 4, 3, 4, 3, 4, 3])).tolist()  # 4 rising, then 5 alternating
        [0.5555555555555556, 0.6666666666666666]
    """
    sign = np.sign(np.diff(X, axis=-1))
    lead, n = sign.shape[:-1], sign.shape[-1]
    rows = int(np.prod(lead))
    flat = sign.reshape(rows, n)
    in_long = np.zeros(rows)
    for direction in (1, -1):
        row, _, length = runs(flat == direction)
        keep = length >= 3
        in_long += np.bincount(row[keep], weights=length[keep], minlength=rows)
    row, _, length = runs(flat[:, 1:] * flat[:, :-1] == -1)  # runs of sign flips: r flips cover r + 1 increments
    keep = length >= 3
    alternating = np.bincount(row[keep], weights=length[keep] + 1, minlength=rows)
    return np.stack([1 - in_long / n, alternating / n], axis=-1).reshape(*lead, 2)


class SymbolicFeatures(PerChannelFeatures):
    """Per-channel symbolic dynamics: Porta's pattern classes, Lempel-Ziv complexity and fragmentation.

    Args:
        features: Names from :data:`SYMBOLIC_FEATURES`; all by default.
        levels: Number of equal bins of the window's range for Porta's patterns.
        delay: Samples between the symbols of a word of Porta's patterns.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.

    Example:
        >>> x = np.random.default_rng(0).standard_normal((2, 3, 128))
        >>> SymbolicFeatures(features=["lempel_ziv"]).fit_transform(x).shape
        (2, 3)
    """

    def __init__(
        self,
        features: Sequence[str] | None = None,
        levels: int = 6,
        delay: int = 1,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.features = features
        self.levels = levels
        self.delay = delay
        self.channel_names = channel_names

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Record the input shape and check the parameters against it.

        Raises:
            ValueError: If ``levels`` or ``delay`` is below 1, or a window is too short for a word.
        """
        super().fit(X, y)
        self._selected()
        if self.levels < 1 or self.delay < 1:
            raise ValueError("SymbolicFeatures needs levels >= 1 and delay >= 1")
        if self.n_timesteps_ < 2 * self.delay + 1:
            raise ValueError(f"Windows of {self.n_timesteps_} samples are too short for words {self.delay} apart")
        return self

    def _selected(self) -> list[str]:
        names = list(self.features) if self.features is not None else list(SYMBOLIC_FEATURES)
        unknown = sorted(set(names) - set(SYMBOLIC_FEATURES))
        if unknown:
            raise ValueError(f"Unknown symbolic features {unknown}; available: {list(SYMBOLIC_FEATURES)}")
        return names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        selected = self._selected()
        computed: dict[str, FloatArray] = {}
        if any(n.startswith("pattern_") for n in selected):
            patterns = np.moveaxis(porta_patterns(X, self.levels, self.delay), -1, 0)
            computed.update(zip(SYMBOLIC_FEATURES[:4], patterns, strict=True))
        if "lempel_ziv" in selected:
            computed["lempel_ziv"] = lempel_ziv(X)
        if any(n.startswith("fragmentation_") for n in selected):
            computed.update(zip(SYMBOLIC_FEATURES[5:], np.moveaxis(fragmentation(X), -1, 0), strict=True))
        return np.stack([computed[n] for n in selected], axis=2)

    def _statistic_names(self) -> list[str]:
        return self._selected()
