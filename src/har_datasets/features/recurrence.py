"""Recurrence quantification analysis (RQA): how a signal's trajectory returns near where it has been.

The window is standardised and delay-embedded (``dimension`` samples, ``delay`` seconds apart). Two points of the
trajectory recur when they are within a radius; the radius of each window is chosen so that a fixed share of the pairs
recur (``recurrence_rate``), which keeps the measures comparable between quiet and busy windows. The recurrence plot
is then summarised as in Webber & Zbilut (1994) and Marwan et al. (2007):

* ``radius``: the radius that gives that recurrence rate, in standard deviations of the window;
* ``determinism``: the share of recurrent points on diagonal lines (stretches of the trajectory that run alongside
  an earlier stretch) at least ``min_line`` long; high for periodic and deterministic signals, low for noise;
* ``laminarity``: the share on vertical lines (the trajectory staying near one state);
* ``mean_diagonal``, ``max_diagonal`` (seconds): how long such stretches last, on average and at most;
* ``diagonal_entropy``: the Shannon entropy (nats) of the diagonal lines' lengths;
* ``trapping_time`` (seconds): the mean length of the vertical lines.

The main diagonal (each point with itself) is left out of every count.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from har_datasets.core.types import FloatArray
from har_datasets.features._dynamics import embed, pairwise_batch, runs, standardised
from har_datasets.features.base import PerChannelFeatures
from har_datasets.features.complexity import shannon

#: every statistic of :class:`RecurrenceFeatures`, in order
RECURRENCE_STATISTICS: tuple[str, ...] = (
    "radius",
    "determinism",
    "laminarity",
    "mean_diagonal",
    "max_diagonal",
    "diagonal_entropy",
    "trapping_time",
)


def recurrence_matrix(X: FloatArray, dimension: int, delay: int, rate: float) -> tuple[np.ndarray, FloatArray]:
    """Recurrence plots of the rows of ``X`` ``(S, T)``, each at the radius that makes ``rate`` of the pairs recur.

    Returns:
        ``(R, radius)``: boolean ``(S, M, M)`` (the diagonal False) and the radii ``(S,)`` in standard deviations.
    """
    E = embed(standardised(X), dimension, delay)  # (S, M, dimension)
    m = E.shape[1]
    dist = np.zeros((len(E), m, m))  # squared
    for k in range(dimension):
        dist += (E[:, :, None, k] - E[:, None, :, k]) ** 2
    rows, cols = np.triu_indices(m, 1)
    pairs = dist[:, rows, cols]
    q = max(1, math.ceil(rate * pairs.shape[1])) - 1
    threshold = np.partition(pairs, q, axis=1)[:, q]
    R = dist <= threshold[:, None, None]
    R[:, np.arange(m), np.arange(m)] = False
    return R, np.sqrt(threshold)


def _lines(row: np.ndarray, length: np.ndarray, per: int, n: int, min_line: int) -> dict[str, FloatArray]:
    """Totals of the runs of recurrent points (``row``: flat row index, ``per`` rows a series) for ``n`` series."""
    series = row // per
    long = length >= min_line
    total = np.bincount(series, weights=length, minlength=n)
    count = np.bincount(series[long], minlength=n).astype(np.float64)
    points = np.bincount(series[long], weights=length[long], minlength=n)
    longest = np.zeros(n)
    np.maximum.at(longest, series[long], length[long])
    return {"total": total, "count": count, "points": points, "longest": longest, "series": series, "long": long}


def _share(a: FloatArray, b: FloatArray) -> FloatArray:
    out: FloatArray = np.where(b > 0, a / np.where(b > 0, b, 1.0), 0.0)
    return out


def recurrence_quantification(
    X: FloatArray, dimension: int = 3, delay: int = 5, rate: float = 0.1, min_line: int = 2
) -> FloatArray:
    """The RQA statistics (:data:`RECURRENCE_STATISTICS`) of each row of ``X`` ``(S, T)``, line lengths in samples.

    Returns:
        ``(S, 7)``.
    """
    R, radius = recurrence_matrix(X, dimension, delay, rate)
    s, m = R.shape[0], R.shape[1]
    # diagonal lines, from the upper triangle (the plot is symmetric): diagonal k holds R[i, i + k]
    i = np.arange(m)[None, :]
    j = i + np.arange(1, m)[:, None]
    diagonals = R[:, np.broadcast_to(i, j.shape), np.minimum(j, m - 1)] & (j < m)
    row, _, length = runs(diagonals)
    diag = _lines(row, length, m - 1, s, min_line)
    bins = m + 1
    hist = np.bincount(diag["series"][diag["long"]] * bins + length[diag["long"]], minlength=s * bins)
    entropy = shannon(_share(hist.reshape(s, bins).astype(np.float64), diag["count"][:, None]))
    # vertical lines, from the whole plot: by symmetry, the rows' runs
    row, _, length = runs(R)
    vert = _lines(row, length, m, s, min_line)
    return np.stack(
        [
            radius,
            _share(diag["points"], diag["total"]),
            _share(vert["points"], vert["total"]),
            _share(diag["points"], diag["count"]),
            diag["longest"],
            entropy,
            _share(vert["points"], vert["count"]),
        ],
        axis=1,
    )


class RecurrenceFeatures(PerChannelFeatures):
    """Per-channel recurrence quantification (determinism, laminarity, line lengths) at a fixed recurrence rate.

    Every pair of points of a window is compared, so it costs ``T^2`` per window and channel.

    Args:
        fs: Sampling rate of the windows in Hz (required): the delay and line lengths are in seconds.
        dimension: Embedding dimension (samples per point of the trajectory).
        delay: Embedding delay in seconds (at least one sample).
        recurrence_rate: Share of pairs of points that recur; it sets each window's radius.
        min_line: Shortest diagonal or vertical line (points) counted as one.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.

    Example:
        >>> t = np.arange(128) / 50
        >>> x = np.stack([np.sin(2 * np.pi * t), np.random.default_rng(0).standard_normal(128)])[:, None]
        >>> F = RecurrenceFeatures(fs=50).fit_transform(x)
        >>> bool(F[0, 1] > 0.9 > F[1, 1])  # determinism: the sine's trajectory repeats itself, noise does not
        True
    """

    def __init__(
        self,
        *,
        fs: float,
        dimension: int = 3,
        delay: float = 0.1,
        recurrence_rate: float = 0.1,
        min_line: int = 2,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.fs = fs
        self.dimension = dimension
        self.delay = delay
        self.recurrence_rate = recurrence_rate
        self.min_line = min_line
        self.channel_names = channel_names

    def _delay_samples(self) -> int:
        return max(1, round(self.delay * self.fs))

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Record the input shape and check the parameters against it.

        Raises:
            ValueError: If a parameter is out of range, or the windows are too short to embed.
        """
        super().fit(X, y)
        if self.dimension < 1 or self.min_line < 2 or not 0 < self.recurrence_rate < 1:
            raise ValueError("RecurrenceFeatures needs dimension >= 1, min_line >= 2 and 0 < recurrence_rate < 1")
        points = self.n_timesteps_ - (self.dimension - 1) * self._delay_samples()
        if points < 3:
            raise ValueError(
                f"Windows of {self.n_timesteps_} samples leave {points} points after embedding {self.dimension} "
                f"samples {self._delay_samples()} apart: use a smaller dimension or delay"
            )
        return self

    def _chunk_windows(self, n_channels: int, n_timesteps: int) -> int:
        return min(super()._chunk_windows(n_channels, n_timesteps), pairwise_batch(n_channels, n_timesteps))

    def _per_channel(self, X: FloatArray) -> FloatArray:
        n, c, t = X.shape
        F = recurrence_quantification(
            X.reshape(n * c, t), self.dimension, self._delay_samples(), self.recurrence_rate, self.min_line
        )
        F[:, [3, 4, 6]] /= self.fs  # line lengths in seconds
        return F.reshape(n, c, -1)

    def _statistic_names(self) -> list[str]:
        return list(RECURRENCE_STATISTICS)
