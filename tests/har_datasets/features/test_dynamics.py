from __future__ import annotations

import numpy as np
import pytest

from har_datasets.features._dynamics import distribution, embed, log_slope, pairwise_batch, runs, standardised


def test_runs_match_a_loop():
    mask = np.random.default_rng(0).random((4, 3, 17)) < 0.6
    row, start, length = runs(mask)
    expected = []
    for r, seq in enumerate(mask.reshape(-1, 17)):
        t = 0
        while t < 17:
            if seq[t]:
                s = t
                while t < 17 and seq[t]:
                    t += 1
                expected.append((r, s, t - s))
            else:
                t += 1
    assert list(zip(row.tolist(), start.tolist(), length.tolist(), strict=True)) == expected


def test_helpers():
    x = np.arange(10.0)
    assert embed(x, 3, 2).tolist()[0] == [0, 2, 4] and embed(x, 3, 2).shape == (6, 3)
    with pytest.raises(ValueError, match="too short"):
        embed(x, 4, 4)
    z = standardised(np.stack([x, np.ones(10)]))
    assert z[0].mean() == pytest.approx(0) and z[0].std() == pytest.approx(1) and not z[1].any()
    np.testing.assert_allclose(distribution(np.array([[0, 0, 2, 1], [1, 1, 1, 1]]), 3), [[0.5, 0.25, 0.25], [0, 1, 0]])
    assert log_slope(np.array([1.0, 2, 4]), np.array([[3.0, 6, 12], [5.0, 5, 5]])).tolist() == pytest.approx([1, 0])
    assert pairwise_batch(9, 128) >= 1 and pairwise_batch(1, 10**6) == 1
