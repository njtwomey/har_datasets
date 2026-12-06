from __future__ import annotations

import numpy as np
import pytest

import har_datasets as hd
from har_datasets.core import vocabulary as voc


@pytest.fixture
def binary_ds(monkeypatch):
    """60 s at 50 Hz: a wrist accelerometer, a binary motion sensor (on and off every half second) and a signal
    strength; sitting and walking alternate every 10 s."""
    monkeypatch.setattr(voc, "_REGISTERED", dict(voc._REGISTERED))
    hd.register_modality("motion", "1", kind="binary")
    hd.register_modality("signal", "dBm")
    channels = (
        *hd.imu("wrist", modalities=("acc",)),
        hd.ChannelSpec(placement="wrist", modality="motion", axis="value", unit="1"),
        hd.ChannelSpec(placement="wrist", modality="signal", axis="value", unit="dBm"),
    )
    rng = np.random.default_rng(0)
    n = 3000
    data = np.column_stack([
        rng.standard_normal((n, 3)) + np.array([0, 0, 9.8]),
        (np.arange(n) // 25) % 2,
        -70 + rng.standard_normal(n),
    ]).astype(np.float32)  # fmt: skip
    labels = ((np.arange(n) // 500) % 2).astype(np.int16)
    session = hd.Session(subject="1", data=data, labels=labels)
    return hd.HARDataset(name="binary", fs=50.0, channels=channels, classes=("sitting", "walking"), sessions=(session,))
