from __future__ import annotations

import math

import numpy as np

from har_datasets.features.complexity import higuchi_fd, hjorth, katz_fd, permutation_entropy, petrosian_fd
from har_datasets.features.temporal import longest_run


def test_complexity_helpers():
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(1, 2000))
    line = np.linspace(0, 1, 2000)[None]
    assert permutation_entropy(noise)[0] > 0.95
    assert permutation_entropy(line)[0] < 0.05
    assert 1.8 < higuchi_fd(noise)[0] < 2.2
    assert 0.9 < higuchi_fd(line)[0] < 1.1
    assert longest_run(np.array([[True, True, False, True]]))[0] == 0.5


def _higuchi(x: np.ndarray, kmax: int = 8) -> float:
    n, lengths = len(x), []
    for k in range(1, kmax + 1):
        per_start = []
        for m in range(k):
            steps = (n - m - 1) // k
            if steps >= 1:
                total = sum(abs(x[m + i * k] - x[m + (i - 1) * k]) for i in range(1, steps + 1))
                per_start.append(total * (n - 1) / (steps * k) / k)
        lengths.append(np.mean(per_start))
    return float(np.polyfit(np.log(1 / np.arange(1, kmax + 1)), np.log(lengths), 1)[0])


def _katz(x: np.ndarray) -> float:
    d = np.abs(np.diff(x))
    return float(np.log10(len(d)) / (np.log10(len(d)) + np.log10(np.max(np.abs(x - x[0])) / d.sum())))


def _petrosian(x: np.ndarray) -> float:
    d = np.diff(x)
    changes = np.sum(d[1:] * d[:-1] < 0)
    return float(np.log10(len(x)) / (np.log10(len(x)) + np.log10(len(x) / (len(x) + 0.4 * changes))))


def _permutation_entropy(x: np.ndarray, order: int, delay: int) -> float:
    patterns: dict[tuple[int, ...], int] = {}
    for i in range(len(x) - (order - 1) * delay):
        key = tuple(np.argsort(x[i : i + order * delay : delay], kind="stable").tolist())
        patterns[key] = patterns.get(key, 0) + 1
    p = np.array(list(patterns.values())) / sum(patterns.values())
    return float(-(p * np.log(p)).sum() / np.log(math.factorial(order)))


def test_complexity_matches_loops(walk):
    x = walk.reshape(-1, walk.shape[2])[:20]
    np.testing.assert_allclose(higuchi_fd(x), [_higuchi(r) for r in x], rtol=1e-9)
    np.testing.assert_allclose(katz_fd(x), [_katz(r) for r in x], rtol=1e-10)
    np.testing.assert_allclose(petrosian_fd(x), [_petrosian(r) for r in x], rtol=1e-10)
    np.testing.assert_allclose(permutation_entropy(x), [_permutation_entropy(r, 3, 1) for r in x], rtol=1e-10)
    np.testing.assert_allclose(permutation_entropy(x, 4, 2), [_permutation_entropy(r, 4, 2) for r in x], rtol=1e-10)
    activity, mobility, complexity = hjorth(x)
    d1, d2 = np.diff(x, axis=1), np.diff(x, 2, axis=1)
    np.testing.assert_allclose(activity, x.var(axis=1), rtol=1e-12)
    np.testing.assert_allclose(mobility, np.sqrt(d1.var(axis=1) / x.var(axis=1)), rtol=1e-12)
    np.testing.assert_allclose(complexity, np.sqrt(d2.var(axis=1) / d1.var(axis=1)) / mobility, rtol=1e-12)
