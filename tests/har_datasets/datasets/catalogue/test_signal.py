"""The signal helpers shared by the catalogue builders, against the straightforward code they replaced."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from har_datasets.datasets.catalogue import _signal as sig

SEEDS = range(20)


# ---------------------------------------------------------------------- references (the builders' former copies)


def ref_runs(mask):
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def ref_segments(nan, breaks, max_gap, min_len):
    """opportunity's former _segments (pamap2 and vtt_coniot had it with min_len 1)."""
    n = len(nan)
    keep = np.ones(n, dtype=bool)
    for col in nan.T:
        for s, e in zip(*ref_runs(col), strict=True):
            if e - s > max_gap:
                keep[s:e] = False
    segs = []
    for s, e in zip(*ref_runs(keep), strict=True):
        cuts = [s, *(np.flatnonzero(breaks[s + 1 : e]) + s + 1).tolist(), e]
        for a, b in pairwise(cuts):
            ok = np.flatnonzero(~nan[a:b].any(axis=1))
            if len(ok) and ok[-1] - ok[0] + 1 >= min_len:
                segs.append((a + int(ok[0]), a + int(ok[-1]) + 1))
    return segs


def ref_fill(x):
    """vtt_coniot's former _fill."""
    x = x.copy()
    idx = np.arange(len(x))
    for col in x.T:
        bad = np.isnan(col)
        if bad.any():
            col[bad] = np.interp(idx[bad], idx[~bad], col[~bad])
    return x


def ref_valid(t, grid, max_gap):
    """hhar's and wisdm19's former _valid."""
    idx = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    return (grid >= t[0]) & (grid <= t[-1]) & (t[idx] - t[idx - 1] <= max_gap)


def gappy(rng, n=None):
    """Random NaN-riddled data, with runs of every length, NaN edges and a few breaks."""
    n = n or int(rng.integers(1, 400))
    x = rng.normal(size=(n, 3))
    for _ in range(rng.integers(0, 12)):
        a = int(rng.integers(0, n))
        x[a : a + int(rng.integers(1, 60)), int(rng.integers(0, 3))] = np.nan
    breaks = rng.random(n) < 0.01
    return x, breaks


# ---------------------------------------------------------------------- runs and segments


def test_runs():
    starts, ends = sig.runs(np.array([True, True, False, True, False, False, True]))
    assert starts.tolist() == [0, 3, 6] and ends.tolist() == [2, 4, 7]
    assert [len(r) for r in sig.runs(np.zeros(0, dtype=bool))] == [0, 0]
    assert [r.tolist() for r in sig.runs(np.ones(4, dtype=bool))] == [[0], [4]]


def test_outside_long_runs_checks_each_column():
    bad = np.zeros((10, 2), dtype=bool)
    bad[1:3, 0] = True  # 2: kept
    bad[5:9, 1] = True  # 4: dropped
    assert np.flatnonzero(~sig.outside_long_runs(bad, max_run=3)).tolist() == [5, 6, 7, 8]
    assert sig.outside_long_runs(bad[:, 0], max_run=1).tolist() == [True, False, False, *[True] * 7]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("min_len", [1, 5])
def test_segments_match_the_former_copies(seed, min_len):
    rng = np.random.default_rng(seed)
    x, breaks = gappy(rng)
    nan = np.isnan(x)
    assert sig.segments(nan, breaks, max_run=10, min_len=min_len) == ref_segments(nan, breaks, 10, min_len)
    assert sig.segments(nan, max_run=10, min_len=min_len) == ref_segments(nan, np.zeros(len(x), bool), 10, min_len)


def test_segments_edge_cases():
    nan = np.zeros((8, 2), dtype=bool)
    nan[:2, 0] = nan[-1, 1] = True  # missing edges are trimmed
    assert sig.segments(nan, max_run=5) == [(2, 7)]
    assert sig.segments(np.ones((5, 2), dtype=bool), max_run=1) == []  # nothing valid
    assert sig.segments(np.zeros(1, dtype=bool), max_run=1) == [(0, 1)]  # a single sample
    assert sig.segments(np.zeros(4, dtype=bool), max_run=1, min_len=5) == []
    breaks = np.array([False, False, True, False])
    assert sig.segments(np.zeros(4, dtype=bool), breaks, max_run=1) == [(0, 2), (2, 4)]


# ---------------------------------------------------------------------- filling


@pytest.mark.parametrize("seed", SEEDS)
def test_fill_gaps_matches_the_former_copies(seed):
    x, breaks = gappy(np.random.default_rng(seed))
    for s, e in sig.segments(np.isnan(x), breaks, max_run=10):
        np.testing.assert_array_equal(sig.fill_gaps(x[s:e]), ref_fill(x[s:e]))


def test_fill_gaps_with_a_row_mask_and_held_edges():
    x = np.array([[1.0, 10.0], [99.0, 99.0], [3.0, 30.0], [99.0, 99.0]])
    out = sig.fill_gaps(x, np.array([False, True, False, True]))
    np.testing.assert_array_equal(out, [[1, 10], [2, 20], [3, 30], [3, 30]])  # the last row holds the edge value
    assert x[1, 0] == 99.0, "the input is not changed"
    np.testing.assert_array_equal(sig.fill_gaps(np.array([np.nan, 2.0, np.nan, 4.0])), [2, 2, 3, 4])


def test_fill_gaps_keeps_the_dtype_and_skips_clean_data():
    x = np.array([[1.0], [np.inf], [2.0]], dtype=np.float32)
    out = sig.fill_gaps(x, ~np.isfinite(x))
    assert out.dtype == np.float32 and out[1, 0] == np.float32(1.5)
    clean = np.ones((3, 2))
    assert sig.fill_gaps(clean) is clean


def test_fill_gaps_refuses_a_column_without_a_valid_sample():
    with pytest.raises(ValueError, match="column 1"):
        sig.fill_gaps(np.array([[1.0, np.nan], [2.0, np.nan]]))


# ---------------------------------------------------------------------- grids


def stream(rng, n=300):
    """Increasing sample times with jitter, a few long gaps and some samples exactly on grid times."""
    steps = rng.choice([0.003, 0.005, 0.0125], size=n) + rng.random(n) * 1e-3
    steps[rng.random(n) < 0.03] = rng.uniform(0.5, 3.0)  # long gaps
    t = 3.0 + np.cumsum(steps)
    on_grid = rng.random(n) < 0.2
    t[on_grid] = np.round(t[on_grid] * 200) / 200  # exactly k / 200 for some samples
    return np.unique(t)


@pytest.mark.parametrize("seed", SEEDS)
def test_grid_valid_matches_the_former_copies(seed):
    rng = np.random.default_rng(seed)
    t = stream(rng)
    grid = np.arange(int(t[0] * 200) - 50, int(t[-1] * 200) + 50) / 200
    np.testing.assert_array_equal(sig.grid_valid(t, grid, 0.4), ref_valid(t, grid, 0.4))
    assert not sig.grid_valid(t[:1], grid, 0.4).any()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("max_gap", [0.4, 0.004])  # 0.004 < 1 / 200: pieces whose grid points touch
def test_grid_valid_runs_match_the_runs_of_the_full_grid(seed, max_gap):
    rng = np.random.default_rng(seed)
    t = stream(rng)
    for k0, k1 in [(int(t[0] * 200) - 50, int(t[-1] * 200) + 50), (int(t[5] * 200), int(t[-5] * 200)), (5, 4)]:
        expected = sig.runs(ref_valid(t, np.arange(k0, k1 + 1) / 200.0, max_gap))
        got = sig.grid_valid_runs(t, k0, k1, 200.0, max_gap)
        assert [r.tolist() for r in got] == [r.tolist() for r in expected], (k0, k1)


@pytest.mark.parametrize(
    "t",
    [
        [1.0, 3.0, 3.005, 3.01],  # the first step is a long gap: t[0] itself is not valid
        [1.0, 1.005, 4.0, 4.005],  # a gap that ends exactly on a grid time
        [1.0, 1.005, 4.0, 6.0, 6.005],  # a lone sample between two gaps
        [0.1 + 0.2, 0.7, 0.71],  # times that are not exactly k / rate
    ],
)
def test_grid_valid_runs_edge_cases(t):
    t = np.asarray(t)
    for rate in (200.0, 3.0, 0.1 * 3):
        k0, k1 = int(np.floor(t[0] * rate)) - 2, int(np.ceil(t[-1] * rate)) + 2
        expected = sig.runs(ref_valid(t, np.arange(k0, k1 + 1) / rate, 1.0))
        assert [r.tolist() for r in sig.grid_valid_runs(t, k0, k1, rate, 1.0)] == [r.tolist() for r in expected]


@pytest.mark.parametrize("seed", SEEDS)
def test_intersect_runs(seed):
    rng = np.random.default_rng(seed)
    a, b = rng.random(200) < 0.7, rng.random(200) < 0.6
    got = sig.intersect_runs(sig.runs(a), sig.runs(b))
    assert [r.tolist() for r in got] == [r.tolist() for r in sig.runs(a & b)]


def test_interp_columns_matches_np_interp():
    rng = np.random.default_rng(0)
    t, x = np.sort(rng.random(50)), rng.normal(size=(50, 3))
    grid = np.linspace(-0.1, 1.1, 77)
    expected = np.column_stack([np.interp(grid, t, x[:, j]) for j in range(3)])
    np.testing.assert_array_equal(sig.interp_columns(grid, t, x), expected)


def test_resample_filters_only_when_it_downsamples():
    rng = np.random.default_rng(1)
    t = np.arange(400) / 100.0
    x = rng.normal(size=(400, 2))
    grid = np.arange(0, 3.9, 1 / 25)
    sos = butter(4, 0.4 * 25, fs=100.0, output="sos")
    expected = sig.interp_columns(grid, t, sosfiltfilt(sos, x, axis=0))
    np.testing.assert_array_equal(sig.resample(t, x, grid, 25.0, 100.0), expected)
    np.testing.assert_array_equal(sig.resample(t, x, grid, 80.0, 100.0), sig.interp_columns(grid, t, x))
    short = slice(0, sig.MIN_FILTER_LEN)
    np.testing.assert_array_equal(
        sig.resample(t[short], x[short], grid[:5], 25.0, 100.0), sig.interp_columns(grid[:5], t[short], x[short])
    )


def test_resample_attenuates_what_would_alias():
    t = np.arange(5000) / 50.0
    grid = np.arange(0, 99, 1 / 20)
    fast = np.sin(2 * np.pi * 15.0 * t)[:, None]  # above the 10 Hz Nyquist frequency of 20 Hz
    assert np.abs(sig.resample(t, fast, grid, 20.0, 50.0)[100:-100]).max() < 0.01
    assert np.abs(sig.interp_columns(grid, t, fast)).max() > 0.5


@pytest.mark.parametrize("ties", ["left", "right"])
def test_nearest(ties):
    t = np.array([0.0, 1.0, 2.0, 4.0])
    grid = np.array([-1.0, 0.4, 0.5, 1.6, 3.0, 9.0])
    i = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    before, after = grid - t[i - 1], t[i] - grid
    expected = np.where(before <= after if ties == "left" else before < after, i - 1, i)
    np.testing.assert_array_equal(sig.nearest(t, grid, ties=ties), expected)
    assert sig.nearest(t, grid, ties=ties)[[2, 4]].tolist() == ([0, 2] if ties == "left" else [1, 3])
