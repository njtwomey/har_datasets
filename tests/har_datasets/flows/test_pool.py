from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.datasets.registry import _REGISTRY, load
from har_datasets.features import SparseCodingFeatures
from har_datasets.flows import AddMagnitude, Pool, Window
from har_datasets.flows import pool as pool_module


@pytest.fixture
def pool(home, monkeypatch):
    from tests.conftest import SYNTH_INFO, SyntheticBuilder

    class OtherBuilder(SyntheticBuilder):
        info = SYNTH_INFO.model_copy(update={"name": "synthetic_b"})

    monkeypatch.setitem(_REGISTRY, "synthetic_b", OtherBuilder)
    return Pool(datasets=["synthetic", "synthetic_b"], sites=["wrist"], modalities=["acc"], fs=25,
                window=Window(size=2.0, step=1.0, keep_unlabelled=True))  # fmt: skip


def test_pool_stacks_members_in_one_layout(pool, tmp_path):
    cache = hd.Cache(tmp_path / "cache")
    P = pool(cache=cache)
    assert P.dataset == "pool" and P.fingerprint is not None and P.recipe is not None
    assert P.channel_names == ("wrist.acc.x", "wrist.acc.y", "wrist.acc.z") and P.fs == 25
    assert {s.split(":")[0] for s in P.subjects} == {"synthetic", "synthetic_b"}
    assert (P.y == "").any()  # unlabelled windows are kept
    assert len(P.labelled()) == int((P.y != "").sum())
    a = pool.member("synthetic", cache)
    assert a.fingerprint == pool.member_key("synthetic") and a.subjects[0].startswith("synthetic:")
    assert pool(cache=cache).fingerprint == P.fingerprint
    assert len(np.unique(P.sequences[:, 0])) == 2 * len(np.unique(a.sequences[:, 0]))


def test_members_skip_missing_sites(pool):
    chest = pool.model_copy(update={"sites": ["ankle"]})
    with pytest.raises(ValueError, match="No dataset"):
        chest.members()
    capped = pool.model_copy(update={"max_hours": 0.05})
    assert len(capped.member("synthetic")) < len(pool.member("synthetic"))


def test_leave_one_dataset_out(pool):
    P = pool.model_copy(update={"classes": "common"})().labelled()
    folds = hd.Folds.make(P, "lodo")
    assert len(folds.test) == 2 and all(len({s.split(":")[0] for s in t}) == 1 for t in folds.test)
    result = hd.fit_evaluate(
        P, make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), features="statistical", strategy="lodo"
    )
    assert len(result.report.folds) == 2
    with pytest.raises(ValueError, match="lodo"):
        hd.Folds.make(["1", "2"], "lodo")


def test_pretraining_leaves_out_test_subjects(pool, dataset):
    P = pool()
    target = pool.member("synthetic").labelled()
    folds = hd.Folds.make(target, "kfold-2")
    ext = SparseCodingFeatures(n_atoms=4, patch=0.4, stride=0.2, fs=25, max_patches=300, max_iter=2)
    learned = hd.fit_features(target, ext, folds, pretrain=P)
    for fold, test in enumerate(folds.test):
        seen = set(learned.train_subjects[fold])
        assert not seen & set(test)
        assert any(s.startswith("synthetic_b:") for s in seen)  # the other dataset's subjects are all used
    assert learned.matrix(0, target).shape == (len(target), 8)
    with pytest.raises(ValueError, match="layout"):
        hd.fit_features(dataset.window(2.0, 1.0), ext, "kfold-2", pretrain=P)


def test_pool_carries_the_tasks_of_its_members(home, monkeypatch):
    from tests.conftest import MultiTaskBuilder

    monkeypatch.setitem(_REGISTRY, "synthetic_tasks", MultiTaskBuilder)
    pool = Pool(datasets=["synthetic", "synthetic_tasks"], sites=["wrist"], modalities=["acc"], fs=25,
                window=Window(size=2.0, step=1.0), max_hours=0.05)  # fmt: skip
    P = pool()
    assert set(P.tasks) == {"location"} and P.tasks["location"].classes == ("hall", "kitchen", "lounge")
    rooms = P.task("location")
    assert {s.split(":")[0] for s in rooms.subjects} == {"synthetic_tasks"}
    member = pool.member("synthetic_tasks")
    assert len(member.tasks["location"].y) == len(member) and member.n_timesteps == 50


# ---------------------------------------------------------------- loaders and keys


def test_other_loaders_never_share_the_default_loaders_windows(pool, tmp_path):
    cache = hd.Cache(tmp_path / "cache")
    default = pool.member("synthetic", cache)
    halved = pool.member("synthetic", cache, loader=lambda name: load(name).resample(25).with_fingerprint("halved"))
    assert halved.fingerprint == pool.member_key("synthetic", "halved") != default.fingerprint
    assert cache.get_windows(default.fingerprint) is not None and cache.get_windows(halved.fingerprint) is not None
    # data without a fingerprint: computed every time, never cached
    before = len(cache.entries())
    plain = pool.member("synthetic", cache, loader=lambda name: load(name).with_fingerprint(None))
    assert plain.fingerprint is None and len(cache.entries()) == before
    np.testing.assert_array_equal(plain.X, default.X)
    pooled = pool(cache=cache, loader=lambda name: load(name).with_fingerprint(None))
    assert pooled.fingerprint is None and pooled.recipe is not None


def test_the_cap_applies_before_harmonising(pool, monkeypatch):
    seen: list[int] = []
    original = pool_module.harmonise

    def spy(datasets, **kw):
        seen.append(datasets[0].n_samples)
        return original(datasets, **kw)

    monkeypatch.setattr(pool_module, "harmonise", spy)
    full = load("synthetic").n_samples
    pool.model_copy(update={"max_hours": 0.05}).member("synthetic")
    assert seen == [int(0.05 * 3600 * 50)] and seen[0] < full  # only the capped samples are processed


def test_steps_and_classes(pool):
    magnitude = pool.model_copy(update={"steps": [AddMagnitude(modalities=["acc"])]})
    assert magnitude.member_key("synthetic") != pool.member_key("synthetic")
    assert magnitude().channel_names[-1] == "wrist.acc.norm"
    walking = pool.model_copy(update={"classes": ["walking"]})()
    assert walking.classes == ("walking",) and set(np.unique(walking.y)) <= {"walking", ""}
    a = pool.model_copy(update={"classes": ["walking", "sitting"]})()
    b = pool.model_copy(update={"classes": ["sitting", "walking"]})()
    assert a.fingerprint == b.fingerprint
    with pytest.raises(ValueError, match="Unknown classes"):  # a typo, caught when the pool is made
        Pool(fs=25, classes=["walkng"])
    with pytest.warns(UserWarning, match=r"classes \['lying'\] not in this dataset"):
        pool.model_copy(update={"classes": ["walking", "lying"]})()


def test_licences_are_reported(pool, monkeypatch):
    from tests.conftest import SYNTH_INFO, SyntheticBuilder

    class Restricted(SyntheticBuilder):
        info = SYNTH_INFO.model_copy(update={"name": "synthetic_b", "license": "CC BY-NC 4.0"})

    monkeypatch.setitem(_REGISTRY, "synthetic_b", Restricted)
    with pytest.warns(UserWarning, match="synthetic_b allows non-commercial use only"):
        pool.model_copy(update={"max_hours": 0.05})()
