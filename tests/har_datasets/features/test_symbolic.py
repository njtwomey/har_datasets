from __future__ import annotations

import numpy as np
import pytest

from har_datasets.features import SymbolicFeatures
from har_datasets.features.symbolic import SYMBOLIC_FEATURES, fragmentation, lempel_ziv, porta_patterns, symbols


def _lz(bits: list[bool]) -> int:
    """The Lempel-Ziv complexity, step for step as Kaspar & Schuster's parse (1-based, as usually written)."""
    s, n = [None, *bits], len(bits)
    i, c, u, v, vmax = 0, 1, 1, 1, 1
    while u + v <= n:
        if s[i + v] == s[u + v]:
            v += 1
        else:
            vmax, i = max(v, vmax), i + 1
            if i == u:
                c, u, v, i, vmax = c + 1, u + vmax, 1, 0, 1
            else:
                v = 1
    return c + (v != 1)


def _porta(x: np.ndarray, levels: int, delay: int) -> list[float]:
    s = np.minimum(((x - x.min()) / (x.max() - x.min()) * levels).astype(int), levels - 1)
    classes = []
    for i in range(len(s) - 2 * delay):
        a, b = s[i + delay] - s[i], s[i + 2 * delay] - s[i + delay]
        classes.append(0 if a == b == 0 else 1 if (a == 0) != (b == 0) else 2 if a * b > 0 else 3)
    return [classes.count(k) / len(classes) for k in range(4)]


def _fragmentation(x: np.ndarray) -> list[float]:
    d, in_long, alternating, i = np.sign(np.diff(x)), 0, 0, 0
    n = len(d)
    while i < n:  # runs of one sign
        j = i
        while j + 1 < n and d[j + 1] == d[i]:
            j += 1
        in_long += j - i + 1 if d[i] != 0 and j - i + 1 >= 3 else 0
        i = j + 1
    i = 0
    while i < n:  # stretches whose sign flips at every step
        j = i
        while j + 1 < n and d[j] != 0 and d[j + 1] == -d[j]:
            j += 1
        alternating += j - i + 1 if j - i + 1 >= 4 else 0
        i = j + 1
    return [1 - in_long / n, alternating / n]


def test_symbolic_measures_match_their_definitions(walk):
    x = walk.reshape(-1, walk.shape[2])[:12]
    x = np.round(x, 1)  # some ties, so zero increments and equal symbols occur
    for levels, delay in [(6, 1), (4, 3)]:
        np.testing.assert_allclose(porta_patterns(x, levels, delay), [_porta(r, levels, delay) for r in x])
    expected = [_lz((r > np.median(r)).tolist()) * np.log2(len(r)) / len(r) for r in x]
    np.testing.assert_allclose(lempel_ziv(x), expected, rtol=1e-12)
    np.testing.assert_allclose(fragmentation(x), [_fragmentation(r) for r in x], rtol=1e-12)


def test_lempel_ziv_of_regular_and_random_bits():
    rng = np.random.default_rng(0)
    assert lempel_ziv(rng.standard_normal((20, 4096))).mean() == pytest.approx(1.0, abs=0.1)
    assert lempel_ziv(np.sin(np.arange(4096) / 10)) < 0.05
    assert [_lz(list(s)) for s in ["0", "01", "0000", "0101"]] == [1, 2, 2, 3]
    for bits in ["0", "01", "0000", "0101", "0001101001000101"]:
        values = np.array([float(b) for b in bits])
        assert lempel_ziv(values) * len(bits) / max(np.log2(len(bits)), 1) == pytest.approx(_lz(list(bits))) or (
            len(bits) == 1
        )


def test_symbolic_features_and_checks():
    x = np.random.default_rng(1).standard_normal((3, 2, 64))
    f = SymbolicFeatures(channel_names=["a", "b"]).fit(x)
    F = f.transform(x)
    assert F.shape == (3, 2 * len(SYMBOLIC_FEATURES)) and np.isfinite(F).all()
    np.testing.assert_allclose(F.reshape(3, 2, -1)[..., :4].sum(axis=2), 1)
    assert symbols(np.ones(5), 6).tolist() == [0] * 5
    picked = SymbolicFeatures(features=["fragmentation_pas", "pattern_2uv"]).fit(x)
    np.testing.assert_allclose(picked.transform(x), F.reshape(3, 2, -1)[..., [6, 3]].reshape(3, -1))
    with pytest.raises(ValueError, match="Unknown symbolic"):
        SymbolicFeatures(features=["lz"]).fit(x)
    with pytest.raises(ValueError, match="too short"):
        SymbolicFeatures(delay=40).fit(x)
