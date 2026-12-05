from __future__ import annotations

import numpy as np

from har_datasets.features.complexity import higuchi_fd, permutation_entropy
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
