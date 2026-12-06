"""Signal helpers shared by the catalogue builders.

Raw recordings need the same few steps again and again: find the runs of missing samples, interpolate the short
ones, split a recording at the long ones and at timestamp breaks, and put irregular streams on a uniform grid (low-pass
filtering first when that downsamples them). The builders call these instead of keeping their own copies.
"""

from __future__ import annotations

from functools import cache
from itertools import pairwise
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, sosfiltfilt

type FloatArray = npt.NDArray[np.floating]
type BoolArray = npt.NDArray[np.bool_]
type IntArray = npt.NDArray[np.intp]

#: a stream sampled faster than this multiple of the target rate is low-pass filtered before it is resampled ...
ANTI_ALIAS_ABOVE = 1.5
#: ... at this fraction of the target rate (4th-order zero-phase Butterworth)
ANTI_ALIAS_CUTOFF = 0.4
#: streams with at most this many samples are resampled without that filter (too short for its edge padding)
MIN_FILTER_LEN = 30
#: the samples :func:`lowpass` pads each edge with (scipy's default for its two second-order sections)
LOWPASS_PADLEN = 3 * (2 * 2 + 1)


def runs(mask: npt.ArrayLike) -> tuple[IntArray, IntArray]:
    """Start (inclusive) and end (exclusive) indices of the runs of True in ``mask``."""
    d = np.diff(np.concatenate(([0], np.asarray(mask).astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _columns(bad: npt.ArrayLike) -> BoolArray:
    """``bad`` as an (n, k) boolean array (a 1-D mask is one column)."""
    out = np.asarray(bad, dtype=bool)
    return out[:, None] if out.ndim == 1 else out


def outside_long_runs(bad: npt.ArrayLike, max_run: int) -> BoolArray:
    """Which rows lie outside every run of more than ``max_run`` invalid samples.

    Args:
        bad: ``(n,)`` or ``(n, k)``: which samples are invalid. Each column is checked on its own.
        max_run: The longest run of invalid samples that is kept (to be filled by :func:`fill_gaps`).

    Returns:
        ``(n,)``: False inside a longer run of any column.
    """
    flags = _columns(bad)
    keep = np.ones(len(flags), dtype=bool)
    for col in flags.T:
        starts, ends = runs(col)
        long = ends - starts > max_run
        for s, e in zip(starts[long], ends[long], strict=True):
            keep[s:e] = False
    return keep


def segments(
    bad: npt.ArrayLike, breaks: npt.ArrayLike | None = None, *, max_run: int, min_len: int = 1
) -> list[tuple[int, int]]:
    """The ``[start, stop)`` pieces of a recording worth keeping.

    A recording is split where a column has more than ``max_run`` invalid samples in a row (those rows are dropped)
    and where ``breaks`` says a new piece starts (after a timestamp gap, say). Each piece is then trimmed to start and
    end on a row where every column is valid, so that :func:`fill_gaps` has a value on both sides of every gap left.

    Args:
        bad: ``(n,)`` or ``(n, k)``: which samples are invalid (missing, say), per column.
        breaks: ``(n,)``: True where a sample starts a new piece; None: no breaks.
        max_run: The longest run of invalid samples in a column that does not split the recording.
        min_len: Shorter pieces (after trimming) are dropped.

    Returns:
        The pieces in order.
    """
    flags = _columns(bad)
    row_bad = flags.any(axis=1)
    starts = None if breaks is None else np.asarray(breaks, dtype=bool)
    out = []
    for s, e in zip(*runs(outside_long_runs(flags, max_run)), strict=True):
        inner = [] if starts is None else (np.flatnonzero(starts[s + 1 : e]) + s + 1).tolist()
        for a, b in pairwise([int(s), *inner, int(e)]):
            ok = np.flatnonzero(~row_bad[a:b])
            if len(ok) and ok[-1] - ok[0] + 1 >= min_len:
                out.append((a + int(ok[0]), a + int(ok[-1]) + 1))
    return out


def fill_gaps(x: npt.ArrayLike, bad: npt.ArrayLike | None = None) -> FloatArray:
    """``x`` with its invalid samples linearly interpolated from the valid ones, column by column.

    Invalid samples before the first valid one of a column, or after the last, take its value (as :func:`numpy.interp`
    does).

    Args:
        x: ``(n,)`` or ``(n, k)`` values.
        bad: Which samples are invalid: the shape of ``x``, or ``(n,)`` to flag whole rows. Default: the NaNs.

    Returns:
        ``x`` itself when nothing is invalid, else a copy of the same dtype.

    Raises:
        ValueError: If a column has invalid samples but no valid one.
    """
    values = np.asarray(x)
    flags = np.isnan(values) if bad is None else np.asarray(bad, dtype=bool)
    if not flags.any():
        return values
    out = values.copy()
    table = out.reshape(len(out), -1)  # a view: the columns of out
    flags = np.broadcast_to(flags.reshape(len(flags), -1), table.shape)
    idx = np.arange(len(table))
    for j in range(table.shape[1]):
        b = flags[:, j]
        if not b.any():
            continue
        good = ~b
        if not good.any():
            raise ValueError(f"column {j} has no valid sample to interpolate from")
        table[b, j] = np.interp(idx[b], idx[good], table[good, j])
    return out


def grid_valid(t: npt.ArrayLike, grid: npt.ArrayLike, max_gap: float) -> BoolArray:
    """Which times of ``grid`` lie within the span of the samples ``t`` and not in a gap of more than ``max_gap``.

    A grid time that equals the sample ending a long gap counts as inside it, and so does the first sample when the
    first step is a long gap.

    Args:
        t: Sample times, increasing.
        grid: Times to check.
        max_gap: The longest step between samples that interpolation may bridge.

    Returns:
        One flag per grid time (all False with fewer than two samples).
    """
    t = np.asarray(t)
    grid = np.asarray(grid)
    if len(t) < 2:
        return np.zeros(len(grid), dtype=bool)
    i = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    valid: BoolArray = (grid >= t[0]) & (grid <= t[-1]) & (t[i] - t[i - 1] <= max_gap)
    return valid


def grid_valid_runs(t: npt.ArrayLike, k0: int, k1: int, rate: float, max_gap: float) -> tuple[IntArray, IntArray]:
    """The runs of :func:`grid_valid` on the grid ``np.arange(k0, k1 + 1) / rate``, without building that grid.

    The result is the same as ``runs(grid_valid(t, np.arange(k0, k1 + 1) / rate, max_gap))``, but it costs one step
    per gap rather than per grid point, which matters for grids of hours at hundreds of Hz.

    Args:
        t: Sample times, strictly increasing.
        k0: Index of the first grid time; grid time ``k`` is ``k / rate``.
        k1: Index of the last grid time.
        rate: Grid rate (Hz).
        max_gap: The longest step between samples that interpolation may bridge.

    Returns:
        Start (inclusive) and end (exclusive) of each run, as offsets from ``k0``.
    """
    t = np.asarray(t, dtype=np.float64)
    none = np.zeros(0, dtype=np.intp)
    if len(t) < 2 or k1 < k0:
        return none, none
    # the stream falls into pieces at its long gaps; a grid time equal to the sample that ends a long gap is in it
    gap_ends = np.flatnonzero(np.diff(t) > max_gap) + 1
    first, last = np.r_[0, gap_ends], np.r_[gap_ends, len(t)] - 1
    starts = _first_index(t[first], rate, strict=first > 0)
    ends = _last_index(t[last], rate) + 1
    if last[0] == 0:  # the first step is a long gap: grid_valid rejects t[0] itself too
        ends[0] = starts[0]
    starts, ends = np.maximum(starts, k0), np.minimum(ends, k1 + 1)
    keep = starts < ends
    starts, ends = starts[keep], ends[keep]
    if len(starts) > 1:  # pieces whose grid points touch make one run
        new = np.r_[True, starts[1:] > ends[:-1]]
        starts, ends = starts[new], ends[np.r_[new[1:], True]]
    return (starts - k0).astype(np.intp), (ends - k0).astype(np.intp)


def _first_index(x: FloatArray, rate: float, strict: BoolArray) -> npt.NDArray[np.int64]:
    """The smallest ``k`` with ``k / rate >= x`` (``> x`` where ``strict``), as the grid computes ``k / rate``."""
    k = np.ceil(x * rate).astype(np.int64)
    for _ in range(2):  # x * rate may round across an integer; k / rate is what the grid compares
        k -= np.where(strict, (k - 1) / rate > x, (k - 1) / rate >= x)
        k += np.where(strict, k / rate <= x, k / rate < x)
    return k


def _last_index(x: FloatArray, rate: float) -> npt.NDArray[np.int64]:
    """The largest ``k`` with ``k / rate <= x``, as the grid computes ``k / rate``."""
    k = np.floor(x * rate).astype(np.int64)
    for _ in range(2):
        k += (k + 1) / rate <= x
        k -= k / rate > x
    return k


def intersect_runs(a: tuple[IntArray, IntArray], b: tuple[IntArray, IntArray]) -> tuple[IntArray, IntArray]:
    """The runs where both masks hold, given the runs of each (as :func:`runs` returns them)."""
    (a0, a1), (b0, b1) = a, b
    starts, ends = [], []
    i = j = 0
    while i < len(a0) and j < len(b0):
        s, e = max(a0[i], b0[j]), min(a1[i], b1[j])
        if s < e:
            starts.append(s)
            ends.append(e)
        if a1[i] < b1[j]:
            i += 1
        else:
            j += 1
    return np.asarray(starts, dtype=np.intp), np.asarray(ends, dtype=np.intp)


def interp_columns(grid: npt.ArrayLike, t: npt.ArrayLike, x: npt.ArrayLike) -> FloatArray:
    """Every column of ``x`` (sampled at the increasing times ``t``) linearly interpolated at the times ``grid``.

    Returns:
        ``(len(grid), k)`` float64 values.
    """
    grid = np.asarray(grid)
    times = np.asarray(t, dtype=np.float64)  # what np.interp makes of them anyway
    values = np.asarray(x)
    out = np.empty((len(grid), values.shape[1]))
    for j in range(values.shape[1]):
        out[:, j] = np.interp(grid, times, values[:, j])
    return out


def lowpass(x: npt.ArrayLike, cutoff: float, fs: float) -> FloatArray:
    """``x`` (sampled at ``fs`` Hz) through a 4th-order zero-phase Butterworth low-pass at ``cutoff`` Hz (axis 0)."""
    out: FloatArray = sosfiltfilt(_butter(cutoff, fs), x, axis=0)
    return out


@cache
def _butter(cutoff: float, fs: float) -> FloatArray:
    """The second-order sections of :func:`lowpass`'s filter (designed once per cut-off and rate; do not modify)."""
    sos: FloatArray = butter(4, cutoff, fs=fs, output="sos")
    return sos


def resample(t: npt.ArrayLike, x: npt.ArrayLike, grid: npt.ArrayLike, fs: float, native_fs: float) -> FloatArray:
    """``x``, sampled at times ``t`` (about ``native_fs`` Hz), linearly interpolated at a uniform ``grid`` at ``fs`` Hz.

    When that downsamples by more than :data:`ANTI_ALIAS_ABOVE`, ``x`` is low-pass filtered first, at
    :data:`ANTI_ALIAS_CUTOFF` ``* fs``, so that what lies above the new Nyquist frequency does not fold into the
    signal; streams of at most :data:`MIN_FILTER_LEN` samples are not filtered.

    Returns:
        ``(len(grid), k)`` float64 values.
    """
    if native_fs > ANTI_ALIAS_ABOVE * fs and len(np.asarray(t)) > MIN_FILTER_LEN:
        x = lowpass(x, ANTI_ALIAS_CUTOFF * fs, native_fs)
    return interp_columns(grid, t, x)


def nearest(t: npt.ArrayLike, grid: npt.ArrayLike, *, ties: Literal["left", "right"] = "left") -> IntArray:
    """Index of the sample of ``t`` nearest to each time of ``grid``.

    Args:
        t: Sample times, increasing, at least two.
        grid: Times to look up.
        ties: Which of two equally near samples wins: the earlier ("left") or the later ("right").

    Returns:
        One index into ``t`` per grid time.
    """
    t = np.asarray(t)
    grid = np.asarray(grid)
    i = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    before, after = grid - t[i - 1], t[i] - grid
    left = before <= after if ties == "left" else before < after
    out: IntArray = i - left
    return out
