from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.stats import norm

from har_datasets.features import EntropyFeatures
from har_datasets.features.entropy import (
    ENTROPY_FEATURES,
    dispersion_entropy,
    sample_entropy,
    statistical_complexity,
    svd_entropy,
)


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std()


def _templates(z: np.ndarray, m: int, count: int) -> np.ndarray:
    return np.array([z[i : i + m] for i in range(count)])


def _coarse(z: np.ndarray, scale: int) -> np.ndarray:
    return z[: len(z) // scale * scale].reshape(-1, scale).mean(axis=1)


def _sampen(z: np.ndarray, m: int, r: float) -> float:
    count = len(z) - m

    def pairs(length: int) -> int:
        t = _templates(z, length, count)
        return sum(int((np.abs(t[i + 1 :] - t[i]).max(axis=1) <= r).sum()) for i in range(count))

    b, a = pairs(m), pairs(m + 1)
    return -math.log(a / b) if a else math.log(count * (count - 1) / 2)


def _apen(z: np.ndarray, m: int, r: float) -> float:
    def phi(length: int) -> float:
        count = len(z) - length + 1
        t = _templates(z, length, count)
        return float(np.mean([np.log((np.abs(t - t[i]).max(axis=1) <= r).mean()) for i in range(count)]))

    return phi(m) - phi(m + 1)


def _fuzzyen(z: np.ndarray, m: int, r: float) -> float:
    count = len(z) - m

    def phi(length: int) -> float:
        t = _templates(z, length, count)
        t = t - t.mean(axis=1, keepdims=True)
        total = sum(np.exp(-(np.abs(t - t[i]).max(axis=1) ** 2) / r).sum() - 1 for i in range(count))
        return total / (count * (count - 1))

    return math.log(phi(m)) - math.log(phi(m + 1))


def _dispen(x: np.ndarray, m: int, c: int) -> float:
    classes = np.clip(np.round(c * norm.cdf(x, x.mean(), x.std()) + 0.5), 1, c).astype(int)
    words = [tuple(classes[i : i + m]) for i in range(len(x) - m + 1)]
    p = np.array([words.count(w) for w in set(words)]) / len(words)
    return float(-(p * np.log(p)).sum() / math.log(c**m))


def _svden(x: np.ndarray, order: int) -> float:
    s = np.linalg.svd(_templates(_z(x), order, len(x) - order + 1), compute_uv=False)
    p = s / s.sum()
    return float(-(p * np.log(p)).sum() / math.log(order))


def _complexity(x: np.ndarray, order: int) -> float:
    patterns = list(itertools.permutations(range(order)))
    counts = dict.fromkeys(patterns, 0)
    for i in range(len(x) - order + 1):
        counts[tuple(np.argsort(x[i : i + order], kind="stable").tolist())] += 1
    p = np.array(list(counts.values())) / (len(x) - order + 1)
    n = len(p)

    def h(q: np.ndarray) -> float:
        q = q[q > 0]
        return float(-(q * np.log(q)).sum())

    js = h((p + 1 / n) / 2) - h(p) / 2 - math.log(n) / 2
    q0 = -2 / ((n + 1) / n * math.log(n + 1) - 2 * math.log(2 * n) + math.log(n))
    return q0 * js * h(p) / math.log(n)


def test_entropies_match_their_definitions(walk):
    x = walk.reshape(-1, walk.shape[2])[:6]
    F = EntropyFeatures(scales=(1, 2, 3)).fit_transform(x[:, None, :])
    names = list(ENTROPY_FEATURES)
    for row, series in zip(F, x, strict=True):
        z = _z(series)
        expected = {
            "sample_entropy": _sampen(z, 2, 0.2),
            "approximate_entropy": _apen(z, 2, 0.2),
            "fuzzy_entropy": _fuzzyen(z, 2, 0.2),
            "multiscale_entropy": np.mean([_sampen(_coarse(z, s), 2, 0.2) for s in (1, 2, 3)]),
            "dispersion_entropy": _dispen(series, 2, 6),
            "svd_entropy": _svden(series, 3),
            "statistical_complexity": _complexity(series, 3),
        }
        np.testing.assert_allclose(row, [expected[n] for n in names], rtol=1e-9, atol=1e-12)


def test_other_parameters_match_their_definitions(walk):
    x = walk.reshape(-1, walk.shape[2])[:3]
    for series in x:
        z = _z(series)
        assert sample_entropy(series, 3, 0.3) == pytest.approx(_sampen(z, 3, 0.3), rel=1e-9)
        assert dispersion_entropy(series, 3, 4) == pytest.approx(_dispen(series, 3, 4), rel=1e-9)
        assert svd_entropy(series, 4) == pytest.approx(_svden(series, 4), rel=1e-9)
        assert statistical_complexity(series, 4) == pytest.approx(_complexity(series, 4), rel=1e-9)


def test_entropy_orders_regular_and_random_signals():
    rng = np.random.default_rng(0)
    t = np.arange(256)
    sine, noise = np.sin(2 * np.pi * t / 25), rng.standard_normal(256)
    logistic = np.empty(256)
    logistic[0] = 0.3
    for i in range(1, 256):
        logistic[i] = 4 * logistic[i - 1] * (1 - logistic[i - 1])
    F = EntropyFeatures().fit_transform(np.stack([sine, noise, logistic])[:, None])
    by = dict(zip(ENTROPY_FEATURES, F.T, strict=True))
    for name in ["sample_entropy", "approximate_entropy", "fuzzy_entropy", "multiscale_entropy", "dispersion_entropy"]:
        assert by[name][0] < by[name][1], name  # a sine is more regular than noise
    assert by["svd_entropy"][0] < 0.65 < 0.95 < by["svd_entropy"][1]
    # chaos has structure (forbidden ordinal patterns) that neither noise nor a ramp has
    ramp = statistical_complexity(np.arange(100.0))
    assert ramp == 0 and by["statistical_complexity"][1] < 0.05 < by["statistical_complexity"][2]


def test_entropy_is_scale_free_and_constant_windows_are_regular():
    x = np.random.default_rng(1).standard_normal((3, 2, 64))
    f = EntropyFeatures()
    np.testing.assert_allclose(f.fit_transform(x), f.fit_transform(5 * x - 2), rtol=1e-9, atol=1e-12)
    constant = f.fit_transform(np.ones((1, 1, 64)))
    assert np.isfinite(constant).all() and np.allclose(constant, 0)


def test_undefined_sample_entropy_is_its_bound():
    x = np.random.default_rng(2).standard_normal(20)
    pairs = (20 - 2) * (20 - 3) / 2
    assert sample_entropy(x, 2, 1e-6) == pytest.approx(math.log(pairs))


def test_entropy_checks_its_parameters():
    x = np.zeros((1, 1, 16))
    with pytest.raises(ValueError, match="Unknown entropy features"):
        EntropyFeatures(features=["nope"]).fit(x)
    with pytest.raises(ValueError, match="at least 20 samples"):
        EntropyFeatures().fit(x)  # multiscale's longest scale needs 4 blocks of 5
    with pytest.raises(ValueError, match="tolerance > 0"):
        EntropyFeatures(tolerance=0).fit(np.zeros((1, 1, 64)))
    with pytest.raises(ValueError, match="scales"):
        EntropyFeatures(scales=()).fit(np.zeros((1, 1, 64)))
    assert EntropyFeatures(features=["svd_entropy"]).fit_transform(x).shape == (1, 1)


def test_entropy_batches_do_not_change_the_result(walk, monkeypatch):
    from har_datasets.features import _dynamics

    f = EntropyFeatures(features=["sample_entropy", "approximate_entropy"]).fit(walk)
    whole = f.transform(walk)
    monkeypatch.setattr(_dynamics, "PAIRWISE_BYTES", 1)
    assert f._chunk_windows(3, 128) == 1
    np.testing.assert_array_equal(f.transform(walk), whole)
