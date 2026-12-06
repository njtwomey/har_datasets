"""Built-in steps on channels of registered modalities and sites (a binary motion sensor, a signal strength)."""

from __future__ import annotations

import numpy as np
import pytest

import har_datasets as hd
from har_datasets.core import vocabulary as voc
from har_datasets.flows import AddMagnitude, Exclude, Lowpass, Normalise, Resample, Select, VerticalHorizontal


@pytest.fixture
def ds(monkeypatch):
    monkeypatch.setattr(voc, "_REGISTERED", dict(voc._REGISTERED))
    monkeypatch.setattr(voc, "_REGISTERED_SITES", dict(voc._REGISTERED_SITES))
    hd.register_modality("motion", "1", kind="binary")
    hd.register_modality("signal", "dBm")
    hd.register_site("hallway")
    channels = (
        *hd.imu("wrist", modalities=("acc",)),
        hd.ChannelSpec(placement="hallway", modality="motion", axis="value", unit="1"),
        hd.ChannelSpec(placement="hallway", modality="signal", axis="value", unit="dBm"),
    )
    rng = np.random.default_rng(0)
    n = 400
    data = np.column_stack([
        rng.standard_normal((n, 3)) + np.array([0, 0, 9.8]),
        (np.arange(n) // 50) % 2,  # on and off every 50 samples
        -70 + rng.standard_normal(n),
    ]).astype(np.float32)  # fmt: skip
    session = hd.Session(subject="1", data=data, labels=np.zeros(n, dtype=np.int16))
    return hd.HARDataset(name="custom", fs=20.0, channels=channels, classes=("walking",), sessions=(session,))


def column(ds, name):
    return np.concatenate([s.data[:, ds.channel_names.index(name)] for s in ds.sessions])


def test_select_and_exclude_by_registered_modality_and_site(ds):
    assert Select(modalities=["motion"])(ds).channel_names == ("hallway.motion.value",)
    assert Select(sites=["hallway"])(ds).channel_names == ("hallway.motion.value", "hallway.signal.value")
    assert "hallway.motion.value" not in Exclude(modalities=["motion"])(ds).channel_names
    assert [c.kind for c in ds.channels] == ["vector", "vector", "vector", "binary", "scalar"]


def test_value_steps_leave_binary_channels_alone_unless_named(ds):
    before = column(ds, "hallway.motion.value")
    for step in (Lowpass(cutoff=1.0), Normalise()):
        out = step(ds)
        assert np.array_equal(column(out, "hallway.motion.value"), before)
        assert not np.array_equal(column(out, "hallway.signal.value"), column(ds, "hallway.signal.value"))
    named = Lowpass(cutoff=1.0, modalities=["motion"])(ds)
    assert not np.array_equal(column(named, "hallway.motion.value"), before)
    copied = Lowpass(cutoff=1.0, modalities=["signal"], into="signal_lp")(ds)  # derived names of a registered one
    assert "hallway.signal_lp.value" in copied.channel_names
    every = Lowpass(cutoff=1.0, into="{modality}_lp")(ds)  # no binary copies unless named
    assert "hallway.signal_lp.value" in every.channel_names and "hallway.motion_lp.value" not in every.channel_names


def test_resampling_keeps_binary_channels_binary(ds):
    for fs in (50.0, 8.0):
        out = Resample(fs=fs)(ds)
        assert set(np.unique(column(out, "hallway.motion.value"))) == {0.0, 1.0}
        assert len(np.unique(column(out, "hallway.signal.value"))) > 2  # interpolated as before


def test_derived_steps_only_touch_their_modalities(ds):
    out = VerticalHorizontal()(AddMagnitude()(ds))
    added = [n for n in out.channel_names if n not in ds.channel_names]
    assert added == ["wrist.acc.norm", "wrist.acc.vertical", "wrist.acc.horizontal"]
    assert np.array_equal(column(out, "hallway.motion.value"), column(ds, "hallway.motion.value"))
