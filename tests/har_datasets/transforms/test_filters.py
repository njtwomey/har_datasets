from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.signal import butter, sosfiltfilt

from har_datasets.core.dataset import HARDataset
from har_datasets.transforms import add_tilt, filter_signal, separate_gravity
from har_datasets.transforms.filters import estimate_gravity

FS = 50.0


def _signal(x: np.ndarray, ds: HARDataset) -> HARDataset:
    """``ds`` with its first session's first channel replaced by ``x``."""
    data = ds.sessions[0].data.copy()
    data[:, 0] = x
    return replace(ds, sessions=(replace(ds.sessions[0], data=data), *ds.sessions[1:]))


def test_lowpass_is_zero_phase(dataset):
    x = np.random.default_rng(0).standard_normal(len(dataset.sessions[0]))
    y = filter_signal(_signal(x, dataset), 5.0).sessions[0].data[:, 0].astype(np.float64)
    lags = np.arange(-20, 21)
    xcorr = [np.dot(y[100 + k : -100 + k], x[100:-100]) for k in lags]
    assert lags[int(np.argmax(xcorr))] == 0  # no delay
    # and its impulse response is symmetric
    impulse = np.zeros(len(x))
    impulse[2500] = 1.0
    h = filter_signal(_signal(impulse, dataset), 5.0).sessions[0].data[:, 0]
    np.testing.assert_allclose(h[2500 - 50 : 2500], h[2501:2551][::-1], atol=1e-6)


def test_lowpass_passes_its_band_and_stops_the_rest(dataset):
    t = np.arange(len(dataset.sessions[0])) / FS
    slow, fast = np.sin(2 * np.pi * 1.0 * t), np.sin(2 * np.pi * 20.0 * t)
    passed = filter_signal(_signal(slow, dataset), 5.0).sessions[0].data[500:-500, 0]
    np.testing.assert_allclose(passed, slow[500:-500], atol=1e-4)  # order 4, twice: -8e-6 dB at 1 Hz
    stopped = filter_signal(_signal(fast, dataset), 5.0).sessions[0].data[500:-500, 0]
    assert np.sqrt(np.mean(stopped**2)) < 1e-4  # 20 Hz is two octaves up: about -96 dB


def test_body_and_gravity_add_up_to_the_accelerometer(dataset):
    out = separate_gravity(dataset)
    for s, parts in zip(dataset.sessions, out.sessions, strict=True):
        for placement in ("wrist_right", "chest"):
            acc = [dataset.channel_names.index(f"{placement}.acc.{a}") for a in "xyz"]
            body = [out.channel_names.index(f"{placement}.acc_body.{a}") for a in "xyz"]
            grav = [out.channel_names.index(f"{placement}.acc_grav.{a}") for a in "xyz"]
            np.testing.assert_allclose(parts.data[:, body] + parts.data[:, grav], s.data[:, acc], atol=2e-6)
    lowpassed = filter_signal(dataset, 0.3, order=3, modalities=["acc"]).sessions[0].data
    grav = [out.channel_names.index(f"chest.acc_grav.{a}") for a in "xyz"]
    acc = [dataset.channel_names.index(f"chest.acc.{a}") for a in "xyz"]
    np.testing.assert_allclose(out.sessions[0].data[:, grav], lowpassed[:, acc], atol=1e-5)


def test_one_gravity_estimate_for_every_transform(dataset):
    acc = [dataset.channel_names.index(f"chest.acc.{a}") for a in "xyz"]
    a = dataset.sessions[0].data[:, acc].astype(np.float64)
    sos = butter(3, 0.3, btype="low", fs=FS, output="sos")
    np.testing.assert_array_equal(estimate_gravity(a, FS), sosfiltfilt(sos, a, axis=0))
    np.testing.assert_array_equal(estimate_gravity(a[:10], FS), np.repeat(a[:10].mean(0, keepdims=True), 10, 0))
    grav = [separate_gravity(dataset).channel_names.index(f"chest.acc_grav.{x}") for x in "xyz"]
    np.testing.assert_allclose(
        separate_gravity(dataset).sessions[0].data[:, grav], estimate_gravity(a, FS).astype(np.float32), atol=1e-6
    )
    g = estimate_gravity(a, FS)
    tilt = add_tilt(dataset, cutoff=0.3).sessions[0].data[:, -2]  # chest pitch comes last
    np.testing.assert_allclose(tilt, np.arctan2(-g[:, 0], np.hypot(g[:, 1], g[:, 2])), atol=1e-6)
