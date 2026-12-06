from __future__ import annotations

import numpy as np
import pytest
from joblib import Parallel, delayed, effective_n_jobs, parallel_config

from har_datasets.core.cache import Cache
from har_datasets.core.component import Component
from har_datasets.core.fingerprint import derive
from har_datasets.features import Extractor, FeatureMemory, FeatureSet, make_features
from har_datasets.features.base import workers
from har_datasets.features.compute import compute_features, key_spec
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


def test_features_are_float32_computed_or_cached(windows, tmp_path):
    w = windows.with_fingerprint("abc")
    cold, names = compute_features(w, "hand_crafted", Cache(tmp_path))
    warm, again = compute_features(w, "hand_crafted", Cache(tmp_path))  # a new cache reads the file
    assert cold.dtype == warm.dtype == np.float32
    assert names == again
    np.testing.assert_array_equal(cold, warm)


@pytest.fixture
def memory(monkeypatch):
    """A fresh process-wide feature store, so tests do not see each other's matrices."""
    store = FeatureMemory()
    monkeypatch.setattr("har_datasets.features.compute.feature_memory", store)
    return store


@pytest.mark.parametrize("preset", ["hand_crafted", "peaks"])  # threads, and processes (peaks hold the GIL)
def test_batches_in_parallel_give_the_same_matrix(windows, monkeypatch, preset):
    monkeypatch.setattr("har_datasets.features.compute.BATCH_BYTES", 40 * windows.X[0].size)  # several batches
    serial, names = compute_features(windows, preset, n_jobs=1)
    parallel, again = compute_features(windows, preset, n_jobs=3)
    assert names == again
    np.testing.assert_array_equal(parallel, serial)
    one_batch = make_features(preset, windows.fs, list(windows.channel_names)).fit(windows.X).transform(windows.X)
    np.testing.assert_array_equal(serial, one_batch.astype(np.float32))


def test_workers_is_one_inside_a_joblib_worker():
    assert workers(4, tasks=2) == 2
    assert workers(None, tasks=1000) == effective_n_jobs(-1)
    with parallel_config(n_jobs=2):
        assert workers(None, tasks=1000) == 2
    assert Parallel(n_jobs=2)(delayed(workers)(-1, 100) for _ in range(2)) == [1, 1]


def test_features_of_fingerprinted_windows_are_kept_in_memory(windows, memory):
    w = windows.with_fingerprint("abc")
    first, names = compute_features(w, "statistical")
    assert (memory.hits, memory.misses, len(memory)) == (0, 1, 1)
    second, again = compute_features(w, "statistical")
    assert (memory.hits, memory.misses) == (1, 1)
    assert names == again and second is first  # the same read-only matrix
    assert not second.flags.writeable and second.dtype == np.float32
    compute_features(windows, "statistical")  # no fingerprint: never kept
    compute_features(w, "statistical", Cache(persist="none"))  # a cache of its own: the store is not used
    assert (memory.hits, memory.misses, len(memory)) == (1, 1, 1)


def test_feature_memory_evicts_the_least_recently_used():
    store = FeatureMemory(max_bytes=3 * 400)
    for key in "abc":
        store.put(key, np.zeros((10, 10)), ["x"])  # 400 bytes each as float32
    assert store.get("a") is not None  # now b is the least recently used
    store.put("d", np.zeros((10, 10)), ["x"])
    assert "b" not in store and {"a", "c", "d"} <= {k for k in "abcd" if k in store}
    assert store.nbytes == 1200
    store.put("big", np.zeros((40, 10)), ["x"])  # larger than the store: not kept, nothing evicted
    assert "big" not in store and len(store) == 3
    store.max_bytes = 400  # shrinking evicts
    assert len(store) == 1 and "d" in store
    assert store.get("b") is None and store.misses == 1
    with pytest.raises(ValueError, match="at least 0"):
        store.max_bytes = -1
    store.clear()
    assert len(store) == 0 and store.hits == store.misses == 0


def test_execution_parameters_are_not_part_of_feature_keys(windows, memory):
    serial = FeatureSet(extractors=[Extractor(kind="emd", params={"n_imfs": 1, "n_jobs": 1})])
    parallel = FeatureSet(extractors=[Extractor(kind="emd", params={"n_imfs": 1, "n_jobs": 2})])
    assert derive("abc", serial) == derive("abc", parallel)
    assert '"n_jobs":2' in parallel.model_dump_json()  # still saved with the spec
    assert derive("abc", serial) != derive("abc", FeatureSet(extractors=[Extractor(kind="emd")]))
    one = Component.of("har_datasets.features.emd.EMDFeatures", n_imfs=1, n_jobs=1)
    two = Component.of("har_datasets.features.emd.EMDFeatures", n_imfs=1, n_jobs=2)
    few = windows[:20].with_fingerprint("abc")
    F, _ = compute_features(few, one)
    again, _ = compute_features(few, two)
    assert memory.hits == 1 and again is F
    union = Component.of("sklearn.pipeline.FeatureUnion", transformer_list=[["emd", two]])
    assert '"n_jobs"' not in key_spec(union).model_dump_json()
    plain = Component.of("har_datasets.features.statistical.StatisticalFeatures", statistics=["mean"])
    assert key_spec(plain) == plain
