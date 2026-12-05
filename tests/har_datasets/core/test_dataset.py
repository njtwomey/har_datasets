from __future__ import annotations

import numpy as np
import pytest

import har_datasets as hd
from har_datasets.core.dataset import HARDataset, concat


def test_build_and_cache_roundtrip(dataset, home):
    assert dataset.fs == 50
    assert len(dataset.sessions) == 8
    assert dataset.subjects == ["0", "1", "2", "3"]
    assert dataset.classes == ("running", "sitting", "walking")
    again = hd.load("synthetic", home=home)
    assert again.channel_names == dataset.channel_names
    assert again.sessions[3].meta == {"trial": "1"}
    for a, b in zip(again.sessions, dataset.sessions, strict=True):
        np.testing.assert_array_equal(a.data, b.data)
        np.testing.assert_array_equal(a.labels, b.labels)


def test_unlabelled_samples(dataset):
    durations = dataset.class_durations()
    assert durations["<unlabelled>"] == pytest.approx(8 * 20)
    assert durations["sitting"] == pytest.approx(8 * 40)


def test_select(dataset):
    acc = dataset.select(modalities="acc")
    assert all(c.modality == "acc" for c in acc.channels)
    assert len(acc.channels) == 6
    wrist = dataset.select(sites=["wrist"])
    assert {c.placement for c in wrist.channels} == {"wrist_right"}
    named = dataset.select(["chest.acc.z", "wrist_right.gyro.x"])
    assert named.channel_names == ("chest.acc.z", "wrist_right.gyro.x")
    with pytest.raises(ValueError):
        dataset.select(sites="ankle")
    with pytest.raises(KeyError):
        dataset.select(["nope.acc.x"])


def test_filter_and_relabel(dataset):
    sub = dataset.filter(subjects=["1"], where={"trial": "0"})
    assert len(sub.sessions) == 1
    only = dataset.filter(classes=["walking"])
    assert only.classes == ("walking",)
    coarse = dataset.relabel("coarse")
    assert set(coarse.classes) == {"walking", "sitting", "running"}
    merged = dataset.relabel({"running": "walking"})
    assert merged.classes == ("sitting", "walking")
    assert merged.class_durations()["walking"] == pytest.approx(8 * 40)
    dropped = dataset.relabel({"sitting": None})
    assert "sitting" not in dropped.classes


def test_resample(dataset):
    ds = dataset.resample(25)
    assert ds.fs == 25
    assert len(ds.sessions[0]) == len(dataset.sessions[0]) // 2
    np.testing.assert_allclose(ds.class_durations(), dataset.class_durations(), rtol=0.01)
    assert dataset.resample(50) is dataset
    up = dataset.resample(100)
    assert len(up.sessions[0]) == 2 * len(dataset.sessions[0])


def test_to_frame(dataset):
    df = dataset.to_frame()
    assert len(df) == dataset.n_samples
    assert {"subject", "session", "time", "activity", "trial"} <= set(df.columns)
    assert df["activity"].isna().sum() == 8 * 20 * 50


def test_concat(dataset):
    both = concat([dataset, dataset.relabel({"running": "jogging"})], name="both")
    assert len(both.sessions) == 16
    assert "jogging" in both.classes and "running" in both.classes
    assert both.subjects[0].startswith("synthetic:")
    with pytest.raises(ValueError):
        concat([dataset, dataset.resample(25)])


def test_is_frozen(dataset):
    assert isinstance(dataset, HARDataset)
    with pytest.raises(AttributeError):
        dataset.fs = 10
