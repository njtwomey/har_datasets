"""The HHAR builders on tiny CSVs in the published format (no network).

Every device records the same motion: on the shared arrival clock, ``tau`` seconds after T0, acc x = sin(pi tau),
acc z = 9.81 and gyro x = cos(pi tau). The devices differ in their clocks, as in the published data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, sosfiltfilt

from har_datasets.datasets.catalogue import hhar

T0 = 1_424_696_633.0  # s, Unix time on the arrival clock
SECONDS = 22.0
HEADER = ["Index", "Arrival_Time", "Creation_Time", "x", "y", "z", "User", "Model", "Device", "gt"]


def gt(tau):
    return np.where(tau < 2.0, "null", np.where(tau < 12.0, "walk", "sit"))


def stream(user, device, sensor, rate, creation, arrival, skip=None):
    """Rows of one user x device x sensor stream.

    ``creation(tau)`` gives Creation_Time (ns) and ``arrival(tau)`` Arrival_Time (ms) of a sample taken at ``tau``;
    ``skip`` = (from, to) leaves out the samples in between.
    """
    tau = np.arange(int(SECONDS * rate)) / rate
    if skip is not None:
        tau = tau[(tau < skip[0]) | (tau >= skip[1])]
    x = np.sin(np.pi * tau) if sensor == "acc" else np.cos(np.pi * tau)
    z = np.full_like(tau, 9.81 if sensor == "acc" else 0.0)
    return pd.DataFrame({
        "Arrival_Time": arrival(tau), "Creation_Time": creation(tau), "x": x, "y": 0.0, "z": z,
        "User": user, "Model": device.rpartition("_")[0], "Device": device, "gt": gt(tau),
    })  # fmt: skip


def epoch(offset):
    """A Nexus 4 creation clock: Unix time in ns, ``offset`` s ahead of the arrival clock."""
    return lambda tau: np.round((T0 + tau + offset) * 1e9).astype(np.int64)


def arrival(latency, batch=None):
    """Arrival_Time (ms) after ``latency`` s, delivered in batches every ``batch`` s if given."""

    def at(tau):
        t = tau + latency
        if batch is not None:
            t = np.ceil(np.round(t / batch, 9)) * batch
        return np.round((T0 + t) * 1e3).astype(np.int64)

    return at


def paused_uptime(tau):
    """A Samsung creation clock: uptime (ns) that stood still for the 3 s during which the phone recorded nothing."""
    up = 5000.0 + tau - np.where(tau >= 17.0, 3.0, 0.0)
    return np.round(up * 1e9).astype(np.int64)


@pytest.fixture
def raw(tmp_path):
    base = tmp_path / "extracted" / hhar._DIR
    base.mkdir(parents=True)
    nexus = {"creation": epoch(-0.01), "arrival": arrival(0.02)}
    s3 = {"creation": paused_uptime, "arrival": arrival(0.02, batch=0.05), "skip": (14.0, 17.0)}
    acc = [
        stream("a", "nexus4_1", "acc", 200.0, **nexus),
        stream("a", "s3_1", "acc", 100.0, **s3),
        stream("a", "samsungold_1", "acc", 50.0, **nexus),  # no gyroscope: excluded
        stream("b", "nexus4_2", "acc", 200.0, **nexus),
    ]
    # a row whose clocks are 36 h early, as in user a's nexus4_1
    early = acc[0].iloc[[0]].copy()
    early["Arrival_Time"] -= 36 * 3600 * 1000
    early["Creation_Time"] -= 36 * 3600 * 10**9
    acc.append(early)
    gyro = [
        stream("a", "nexus4_1", "gyro", 200.0, **nexus),
        stream("a", "s3_1", "gyro", 200.0, **s3),
        stream("b", "nexus4_2", "gyro", 200.0, **nexus),
    ]
    for name, parts in (("accelerometer", acc), ("gyroscope", gyro)):
        df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=0)  # rows are not in time order
        df.insert(0, "Index", np.arange(len(df)))
        df[HEADER].to_csv(base / f"Phones_{name}.csv", index=False)
    return tmp_path / "extracted"


@pytest.fixture
def ds(raw, home):
    return hhar.HHAR(home=home).build(root=raw, strict=False)


def tau(ds, s):
    return float(s.meta["start"]) + np.arange(len(s)) / ds.fs - T0 - 0.02


def test_phones_with_a_gyroscope_become_sessions(ds):
    assert ds.subjects == ["a", "b"] and ds.fs == 50.0
    assert [(s.subject, s.meta["device"], s.meta["part"]) for s in ds.sessions] == [
        ("a", "nexus4_1", "0"), ("a", "s3_1", "0"), ("a", "s3_1", "1"), ("b", "nexus4_2", "0"),
    ]  # fmt: skip
    assert ds.sessions[1].meta["model"] == "Samsung Galaxy S3" and ds.sessions[1].meta["kind"] == "phone"


def test_every_device_is_put_on_the_arrival_clock(ds):
    for s in ds.sessions:
        t = tau(ds, s)
        assert t[0] > -0.1, "the row 36 h early does not stretch the session"
        np.testing.assert_allclose(s.data[:, 0], np.sin(np.pi * t), atol=0.03, err_msg=s.meta["device"])
        np.testing.assert_allclose(s.data[:, 3], np.cos(np.pi * t), atol=0.03, err_msg=s.meta["device"])
        np.testing.assert_allclose(s.data[:, 2], 9.81, rtol=1e-3)


def test_a_paused_creation_clock_starts_a_new_piece_at_the_right_time(ds):
    first, second = ds.sessions[1], ds.sessions[2]
    assert 13.9 < tau(ds, first)[-1] < 14.0 and 17.0 <= tau(ds, second)[0] < 17.1


def test_labels_follow_the_arrival_clock(ds):
    for s in ds.sessions:
        t = tau(ds, s)
        names = np.array([*ds.classes, ""])[s.labels]
        expected = np.array([hhar._LABELS[g] or "" for g in gt(t)])
        away = np.min(np.abs(t[:, None] - np.array([2.0, 12.0])[None]), axis=1) > 0.05
        np.testing.assert_array_equal(names[away], expected[away])


def reference_sessions(subject, device, acc, gyro):
    """The former _sessions: the whole 200 Hz grid, validity by searchsorted on it, np.interp over whole streams."""

    def valid(t, grid):
        idx = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
        return (grid >= t[0]) & (grid <= t[-1]) & (t[idx] - t[idx - 1] <= hhar._MAX_GAP)

    start, stop = max(acc.t[0], gyro.t[0]), min(acc.t[-1], gyro.t[-1])
    if stop - start < hhar._MIN_LEN:
        return
    k0 = int(np.ceil(start * hhar.FS)) * hhar._DECIMATE
    k1 = int(np.floor(stop * hhar._OVERSAMPLE))
    grid = np.arange(k0, k1 + 1) / hhar._OVERSAMPLE
    ok = valid(acc.t, grid) & valid(gyro.t, grid)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], ok.astype(np.int8), [0]))))
    sos = butter(4, hhar._CUTOFF, fs=hhar._OVERSAMPLE, output="sos")
    for lo, b in zip(edges[::2], edges[1::2], strict=True):
        a = lo + (-lo) % hhar._DECIMATE
        if (b - a) / hhar._OVERSAMPLE < hhar._MIN_LEN:
            continue
        g = grid[a:b]
        hi = np.column_stack([np.interp(g, s.t, s.xyz[:, j]) for s in (acc, gyro) for j in range(3)])
        g50 = g[:: hhar._DECIMATE]
        idx = np.clip(np.searchsorted(acc.t, g50), 1, len(acc.t) - 1)
        nearer_left = (g50 - acc.t[idx - 1]) <= (acc.t[idx] - g50)
        yield sosfiltfilt(sos, hi, axis=0)[:: hhar._DECIMATE], acc.gt[np.where(nearer_left, idx - 1, idx)], g50[0]


def test_sessions_match_the_whole_grid_reference(raw):
    base = raw / hhar._DIR
    acc = hhar._read(base / "Phones_accelerometer.csv", hhar.HHAR._devices)
    gyro = hhar._read(base / "Phones_gyroscope.csv", hhar.HHAR._devices)
    # and a stream with gaps of every kind: long ones, one ending exactly on a grid time, and a lone sample
    t = np.r_[np.arange(0, 6, 0.004), 7.5, np.arange(9.0, 15.0, 0.0047), np.arange(16.5, 22.0, 0.005)] + T0
    rng = np.random.default_rng(0)
    ragged = hhar._Stream(t=t, xyz=rng.normal(size=(len(t), 3)), gt=np.array(["walk"] * len(t), dtype=object))
    pairs = [(acc[k], gyro[k]) for k in sorted(acc.keys() & gyro.keys())] + [(ragged, gyro[("a", "nexus4_1")])]
    n = 0
    for a, g in pairs:
        got = list(hhar._sessions("a", "nexus4_1", a, g))
        expected = list(reference_sessions("a", "nexus4_1", a, g))
        assert len(got) == len(expected) > 0
        for s, (data, labels, start) in zip(got, expected, strict=True):
            np.testing.assert_array_equal(s.data, data)  # identical, not merely close
            np.testing.assert_array_equal(s.labels, labels)
            assert s.meta["start"] == f"{start:.2f}"
            n += 1
    assert n >= 5


@pytest.mark.parametrize("info", [hhar.PHONE_INFO, hhar.WATCH_INFO])
def test_notes_state_the_constants_the_code_uses(info):
    notes = info.notes
    assert f"Arrival_Time - Creation_Time over {hhar._STALL_WINDOW:g} s, then a {hhar._SMOOTH_WINDOW:g} s" in notes
    assert f"{hhar._OVERSAMPLE:g} Hz grid" in notes and f"Butterworth, {hhar._CUTOFF:g} Hz" in notes
    assert f"pieces shorter than {hhar._MIN_LEN:g} s are dropped" in notes
