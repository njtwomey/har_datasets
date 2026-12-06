from __future__ import annotations

import numpy as np
import pytest

from har_datasets.core.cache import Cache, derive
from har_datasets.evaluation import fit_evaluate
from har_datasets.features import compute_features
from har_datasets.flows import AddMagnitude, Flow, Resample, SeparateGravity, Window
from har_datasets.flows import steps as flow_module
from har_datasets.models import build_model


def test_fingerprints_follow_provenance(dataset):
    assert dataset.fingerprint is not None
    assert dataset.select(modalities=["acc"]).fingerprint is None  # ad-hoc results are never cached
    a = Resample(fs=25).apply(dataset)
    b = Resample(fs=25.0).apply(dataset)
    assert a.fingerprint == b.fingerprint == derive(dataset.fingerprint, Resample(fs=25))
    assert Resample(fs=20).apply(dataset).fingerprint != a.fingerprint
    flow = Flow(steps=[Resample(fs=25)], window=Window(size=2, step=1))
    assert flow(dataset).fingerprint == flow.fingerprints(dataset.fingerprint)[-1]
    assert flow(dataset)[:5].fingerprint is None


@pytest.fixture
def count_resample(monkeypatch):
    calls = {"n": 0}
    original = flow_module.Resample.__call__

    def spy(self, ds):
        calls["n"] += 1
        return original(self, ds)

    monkeypatch.setattr(flow_module.Resample, "__call__", spy)
    return calls


def test_shared_prefix_is_reused(home, dataset, count_resample):
    cache = Cache(persist="all", memory_items=0)  # disk only
    window = Window(size=2, step=1)
    short = Flow(steps=[Resample(fs=25), SeparateGravity()], window=window)
    long = Flow(steps=[Resample(fs=25), SeparateGravity(), AddMagnitude(modalities=["acc_body"])], window=window)
    short(dataset, cache=cache)
    assert count_resample["n"] == 1
    w = long(dataset, cache=cache)  # resumes after SeparateGravity
    assert count_resample["n"] == 1
    assert any(c.axis == "norm" for c in w.channels)
    again = long(dataset, cache=Cache(persist="all", memory_items=0))  # windows from disk
    assert count_resample["n"] == 1
    np.testing.assert_array_equal(again.X, w.X)
    plain = long(dataset)  # no cache: identical result
    np.testing.assert_allclose(plain.X, w.X)


def test_memory_only_cache(home, dataset):
    cache = Cache(persist="none")
    flow = Flow(steps=[Resample(fs=25)], window=Window(size=2, step=1))
    first = flow(dataset, cache=cache)
    assert flow(dataset, cache=cache) is first
    assert cache.hits >= 1
    assert not (home / "cache" / "flows").exists()


def test_cached_features_match_pipeline(home, windows):
    cache = Cache()
    model = build_model("rf_statistical", fs=windows.fs, seed=0)
    union, classifier = model.steps[0][1], model.steps[1][1]
    F, names = compute_features(windows, "statistical", cache)
    assert F.shape[1] == len(names)
    np.testing.assert_allclose(F, union.fit_transform(windows.X), rtol=1e-6)
    direct = fit_evaluate(windows, model, strategy="kfold-2").summary()
    precomputed = fit_evaluate(windows, classifier, strategy="kfold-2", features=F).summary()
    by_name = fit_evaluate(windows, classifier, strategy="kfold-2", features="statistical", cache=cache).summary()
    assert np.isclose(direct.loc["accuracy", "mean"], precomputed.loc["accuracy", "mean"])
    assert np.isclose(by_name.loc["accuracy", "mean"], precomputed.loc["accuracy", "mean"])


def test_memory_level_is_bounded_in_bytes(windows):
    small = windows[:10].with_fingerprint("a")
    other = windows[10:20].with_fingerprint("b")
    cache = Cache(persist="none", memory_bytes=small.X.nbytes + small.y.nbytes + 1)
    cache.put_windows(small)
    assert cache.get_windows("a") is small
    cache.put_windows(other)  # evicts the older one
    assert cache.get_windows("a") is None and cache.get_windows("b") is other
    cache.put_windows(windows.with_fingerprint("big"))  # larger than the limit: never held
    assert cache.get_windows("big") is None
