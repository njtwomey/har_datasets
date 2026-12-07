from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from har_datasets.features import RecurrenceFeatures
from har_datasets.features.recurrence import RECURRENCE_STATISTICS, recurrence_quantification


def _lines(seq: np.ndarray) -> list[int]:
    out, n = [], 0
    for value in [*seq.tolist(), False]:
        if value:
            n += 1
        elif n:
            out.append(n)
            n = 0
    return out


def _rqa(x: np.ndarray, m: int, d: int, rate: float, lmin: int) -> list[float]:
    z = (x - x.mean()) / x.std()
    count = len(z) - (m - 1) * d
    E = np.array([z[i : i + (m - 1) * d + 1 : d] for i in range(count)])
    dist = np.sqrt(((E[:, None] - E[None]) ** 2).sum(axis=-1))
    upper = np.sort(dist[np.triu_indices(count, 1)])
    radius = upper[max(1, math.ceil(rate * len(upper))) - 1]
    R = dist <= radius
    np.fill_diagonal(R, False)
    diagonal = [n for k in range(1, count) for n in _lines(np.diagonal(R, k))]
    vertical = [n for j in range(count) for n in _lines(R[:, j])]
    long_d, long_v = [n for n in diagonal if n >= lmin], [n for n in vertical if n >= lmin]
    p = np.array(list(Counter(long_d).values())) / len(long_d)
    return [
        radius,
        sum(long_d) / sum(diagonal),
        sum(long_v) / sum(vertical),
        float(np.mean(long_d)),
        max(long_d),
        float(-(p * np.log(p)).sum()),
        float(np.mean(long_v)),
    ]


@pytest.mark.parametrize(("m", "d", "rate", "lmin"), [(3, 5, 0.1, 2), (2, 1, 0.2, 3), (1, 1, 0.05, 2)])
def test_recurrence_matches_its_definition(walk, m, d, rate, lmin):
    x = walk.reshape(-1, walk.shape[2])[:5]
    np.testing.assert_allclose(
        recurrence_quantification(x, m, d, rate, lmin), [_rqa(r, m, d, rate, lmin) for r in x], rtol=1e-9
    )


def test_recurrence_tells_rhythm_from_noise(sines, noise):
    f = RecurrenceFeatures(fs=50)
    rhythm, random = (
        f.fit_transform(sines).reshape(-1, 7).mean(axis=0),
        f.fit_transform(noise).reshape(-1, 7).mean(axis=0),
    )
    by = dict(zip(RECURRENCE_STATISTICS, zip(rhythm, random, strict=True), strict=True))
    assert by["determinism"][0] > 0.9 > by["determinism"][1]
    assert by["mean_diagonal"][0] > 2 * by["mean_diagonal"][1]  # seconds the trajectories run alongside
    assert by["diagonal_entropy"][0] > by["diagonal_entropy"][1]


def test_recurrence_names_units_and_checks():
    f = RecurrenceFeatures(fs=50, delay=0.04, channel_names=["a"]).fit(np.zeros((1, 1, 64)))
    assert f._delay_samples() == 2
    assert [n.removeprefix("a__") for n in f.get_feature_names_out()] == list(RECURRENCE_STATISTICS)
    x = np.random.default_rng(0).standard_normal((2, 1, 64))
    in_samples = recurrence_quantification(x[:, 0], 3, 2, 0.1, 2)
    np.testing.assert_allclose(f.transform(x)[:, [3, 4, 6]], in_samples[:, [3, 4, 6]] / 50)
    assert np.isfinite(f.transform(np.ones((1, 1, 64)))).all()
    with pytest.raises(ValueError, match="points after embedding"):
        RecurrenceFeatures(fs=50, dimension=10, delay=1).fit(np.zeros((1, 1, 64)))
    with pytest.raises(ValueError, match="recurrence_rate"):
        RecurrenceFeatures(fs=50, recurrence_rate=1).fit(np.zeros((1, 1, 64)))
