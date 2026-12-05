from __future__ import annotations

import numpy as np
import pytest

from har_datasets.core.cache import Cache
from har_datasets.features.compute import compute_features
from har_datasets.transforms import make_multiscale_windows


def test_multiscale_features_per_scale(dataset, tmp_path):
    w = make_multiscale_windows(dataset, 1.0, [1, 4]).with_fingerprint("abc")
    cache = Cache(tmp_path)
    F, names = compute_features(w, "statistical", cache)
    one, one_names = compute_features(w.view("1s"), "statistical")
    assert F.shape == (len(w), 2 * len(one_names))
    assert names[: len(one_names)] == [f"1s/{n}" for n in one_names]
    assert names[len(one_names)].startswith("4s/")
    np.testing.assert_allclose(F[:, : len(one_names)], one)
    only_long, long_names = compute_features(w, {"4s": "statistical"}, cache)
    assert all(n.startswith("4s/") for n in long_names)
    np.testing.assert_allclose(only_long, F[:, len(one_names) :])
    assert cache.hits >= 1
    with pytest.raises(KeyError):
        compute_features(w, {"9s": "statistical"})
