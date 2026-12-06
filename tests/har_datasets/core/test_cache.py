from __future__ import annotations

import json
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from har_datasets.core.cache import CODECS, KINDS, Cache
from har_datasets.core.dataset import HARDataset
from har_datasets.core.fingerprint import derive
from har_datasets.core.persistence import save_model
from har_datasets.core.windows import Windows
from har_datasets.evaluation import fit_evaluate
from har_datasets.features import compute_features
from har_datasets.flows import AddMagnitude, Flow, Resample, Select, SeparateGravity, Window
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
    windows = windows.with_fingerprint("w")
    model = build_model("rf_statistical", fs=windows.fs, seed=0)
    model.set_params(classifier__n_estimators=10)
    union, classifier = model.steps[0][1], model.steps[1][1]
    F, names = compute_features(windows, "statistical", cache)
    assert F.shape[1] == len(names)
    np.testing.assert_allclose(F, union.fit_transform(windows.X), rtol=1e-5)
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


# ---------------------------------------------------------------- read-only results


def test_results_cannot_be_edited_in_place(home, dataset):
    cache = Cache(persist="none")
    flow = Flow(steps=[Select(modalities=["acc"]), Resample(fs=25)], window=Window(size=2, step=1))
    first = flow(dataset, cache=cache)
    with pytest.raises(ValueError, match="read-only"):
        first.X[:] = 0
    again = flow(dataset, cache=cache)
    assert again is first and np.abs(again.X).sum() > 0
    transformed = flow.transform(dataset, cache=cache)
    with pytest.raises(ValueError, match="read-only"):
        transformed.sessions[0].data[:] = 123.0
    with pytest.raises(ValueError, match="read-only"):
        dataset.sessions[0].labels[:] = 0


def test_features_are_stored_as_read_only_float32(tmp_path):
    cache = Cache(tmp_path)
    F = np.random.default_rng(0).normal(size=(5, 3))
    stored, names = cache.put_features("k", F, ["a", "b", "c"])
    assert stored.dtype == np.float32 and not stored.flags.writeable and names == ["a", "b", "c"]
    np.testing.assert_allclose(stored, F, rtol=1e-6)
    memory = cache.get_features("k")
    disk = Cache(tmp_path).get_features("k")
    assert memory is not None and disk is not None
    for got in (memory[0], disk[0]):
        assert got.dtype == np.float32 and not got.flags.writeable
        np.testing.assert_array_equal(got, stored)
    with pytest.raises(ValueError, match="one column per name"):
        cache.put_features("bad", F, ["a"])


# ---------------------------------------------------------------- damaged entries


def test_damaged_entries_are_misses_and_are_removed(tmp_path, dataset):
    cache = Cache(tmp_path, persist="all", memory_items=0, models=True)
    (tmp_path / "windows").mkdir()
    (tmp_path / "windows" / "w.npz").write_bytes(b"PK\x03\x04 truncated")
    (tmp_path / "features").mkdir()
    (tmp_path / "features" / "f.npz").write_bytes(b"")
    (tmp_path / "datasets" / "d").mkdir(parents=True)
    (tmp_path / "datasets" / "d" / "dataset.json").write_text('{"format_version": 1, "na')
    assert cache.get_windows("w") is None and not (tmp_path / "windows" / "w.npz").exists()
    assert cache.get_features("f") is None and not (tmp_path / "features" / "f.npz").exists()
    assert cache.get_dataset("d") is None and not (tmp_path / "datasets" / "d").exists()
    # a dataset whose table is missing (a crash between its two files), or does not match its metadata
    fp = dataset.with_fingerprint("e")
    cache.put_dataset(fp)
    (tmp_path / "datasets" / "e" / "data.parquet").unlink()
    assert cache.get_dataset("e") is None and not (tmp_path / "datasets" / "e").exists()
    cache.put_dataset(fp)
    meta = json.loads((tmp_path / "datasets" / "e" / "dataset.json").read_text())
    (tmp_path / "datasets" / "e" / "dataset.json").write_text(json.dumps({**meta, "n_samples": 1}))
    assert cache.get_dataset("e") is None
    # a model that cannot be unpickled
    (tmp_path / "models" / "m").mkdir(parents=True)
    (tmp_path / "models" / "m" / "model.json").write_text('{"format": "joblib"}')
    (tmp_path / "models" / "m" / "model.joblib").write_bytes(b"garbage")
    assert cache.get_model("m") is None and not (tmp_path / "models" / "m").exists()
    assert cache.hits == 0 and cache.misses == 6
    # and the next write works as usual
    cache.put_dataset(fp)
    hit = cache.get_dataset("e")
    assert hit is not None and hit.n_samples == dataset.n_samples


# ---------------------------------------------------------------- disk usage


def test_usage_and_prune(tmp_path, windows):
    cache = Cache(tmp_path)
    for key in ("old", "mid", "new"):
        cache.put_windows(windows.with_fingerprint(key))
    cache.put_features("f", np.zeros((10, 2)), ["a", "b"])
    usage = cache.usage()
    assert list(usage.index) == ["windows", "features"]
    assert usage.loc["windows", "entries"] == 3 and usage.loc["windows", "bytes"] > 0
    now = time.time()
    for i, key in enumerate(("old", "mid", "new")):
        os.utime(tmp_path / "windows" / f"{key}.npz", (now - 86400 * (10 - 4 * i),) * 2)  # 10, 6 and 2 days ago
    os.utime(tmp_path / "features" / "f.npz", (now - 86400 * 20,) * 2)
    assert cache.get_windows("old") is not None  # a hit marks it as used now
    assert (tmp_path / "windows" / "old.npz").stat().st_mtime > now - 60
    size = (tmp_path / "windows" / "new.npz").stat().st_size
    freed = cache.prune(unused_for=timedelta(days=5))
    assert {p.name for p in (tmp_path / "windows").iterdir()} == {"old.npz", "new.npz"}
    assert not (tmp_path / "features" / "f.npz").exists() and freed > 0
    assert cache.get_windows("mid") is None  # gone from memory too
    cache.prune(max_bytes=size)  # keeps the most recently used that fit
    assert {p.name for p in (tmp_path / "windows").iterdir()} == {"old.npz"}
    assert cache.prune(max_bytes=0) > 0 and cache.entries().empty


def test_clear(tmp_path, windows):
    cache = Cache(tmp_path)
    cache.put_windows(windows.with_fingerprint("w"))
    cache.put_features("f", np.zeros((2, 1)), ["a"])
    cache.clear()  # memory only
    assert cache.get_windows("w") is not None and len(cache.entries()) == 2
    cache.clear(disk=True)
    assert cache.get_windows("w") is None and cache.get_features("f") is None and cache.entries().empty


# ---------------------------------------------------------------- one store, a codec per kind


def test_every_kind_has_a_codec():
    assert KINDS == tuple(CODECS) == ("datasets", "windows", "features", "models")
    names = {kind: codec.path(Path("c"), "k") for kind, codec in CODECS.items()}
    assert names == {
        "datasets": Path("c/datasets/k"),
        "windows": Path("c/windows/k.npz"),
        "features": Path("c/features/k.npz"),
        "models": Path("c/models/k"),
    }
    assert all(codec.key(path) == "k" for codec, path in zip(CODECS.values(), names.values(), strict=True))


def test_entries_written_before_the_store_was_shared_still_load(tmp_path, dataset, windows):
    """The on-disk layout is unchanged: entries written by the earlier per-kind code (here by hand) are hits."""
    directory = tmp_path / "cache"  # the fixtures keep their data in tmp_path too
    dataset.with_fingerprint("d").save(directory / "datasets" / "d")
    windows.with_fingerprint("w").save(directory / "windows" / "w.npz")
    F = np.random.default_rng(0).normal(size=(4, 2))  # feature caches written before float32 storage hold float64
    (directory / "features").mkdir()
    np.savez(directory / "features" / "f.npz", F=F, names=np.array(["a", "b"]))
    save_model({"a": 1}, directory / "models" / "m", meta={"train_subjects": ["1"]})

    cache = Cache(directory, models=True)
    ds, w, features, model = (
        cache.get_dataset("d"),
        cache.get_windows("w"),
        cache.get_features("f"),
        cache.get_model("m"),
    )
    assert isinstance(ds, HARDataset) and ds.fingerprint == "d" and ds.n_samples == dataset.n_samples
    assert isinstance(w, Windows) and w.fingerprint == "w"
    np.testing.assert_array_equal(w.X, windows.X)
    assert features is not None and features[1] == ["a", "b"] and features[0].dtype == np.float32
    np.testing.assert_allclose(features[0], F, rtol=1e-6)
    assert model == {"a": 1} and cache.hits == 4 and cache.misses == 0
    assert sorted(zip(cache.entries()["kind"], cache.entries()["key"], strict=True)) == [
        ("datasets", "d"), ("features", "f"), ("models", "m"), ("windows", "w"),
    ]  # fmt: skip


def test_the_store_writes_the_documented_layout(tmp_path, dataset, windows):
    directory = tmp_path / "cache"
    cache = Cache(directory, persist="all", models=True)
    cache.put_dataset(dataset.with_fingerprint("d"))
    cache.put_windows(windows.with_fingerprint("w"))
    cache.put_features("f", np.zeros((3, 1)), ["a"])
    assert cache.put_model("m", {"a": 1}) == directory / "models" / "m"
    files = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    assert files == {
        "datasets/d/data.parquet", "datasets/d/dataset.json", "windows/w.npz", "features/f.npz",
        "models/m/model.json", "models/m/model.joblib",
    }  # fmt: skip
    fresh = Cache(directory, models=True)  # and reads it back, from disk
    assert fresh.get_dataset("d") is not None and fresh.get_windows("w") is not None
    assert fresh.get_features("f") is not None and fresh.get_model("m") == {"a": 1}
    assert Cache(directory).get_model("m") is None  # models are only read with models=True
    assert Cache(directory, persist="windows").put_model("x", 1) is None and not (directory / "models" / "x").exists()


def test_kinds_do_not_share_keys_in_memory(windows):
    cache = Cache(persist="none")
    cache.put_windows(windows.with_fingerprint("k"))
    stored, _ = cache.put_features("k", np.ones((2, 1)), ["a"])
    hit, features = cache.get_windows("k"), cache.get_features("k")
    assert isinstance(hit, Windows) and features is not None and features[0] is stored and features[1] == ["a"]
    assert cache.get_dataset("k") is None
