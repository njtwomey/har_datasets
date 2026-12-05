from __future__ import annotations

import numpy as np
import pytest

from har_datasets import features as F


def test_statistics_values():
    x = np.arange(10, dtype=float)[None, None, :]
    f = F.StatisticalFeatures(statistics=["mean", "min", "max", "median", "range"]).fit(x)
    np.testing.assert_allclose(f.transform(x)[0], [4.5, 0, 9, 4.5, 9])
    with pytest.raises(ValueError):
        F.StatisticalFeatures(statistics=["nope"]).fit_transform(x)
