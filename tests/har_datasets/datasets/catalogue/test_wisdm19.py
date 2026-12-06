"""The WISDM 2019 builder on tiny raw files in the published format (no network)."""

from __future__ import annotations

import numpy as np
import pytest

from har_datasets.datasets.catalogue import wisdm19

#: Android uptime clocks (ns) of each device at the start of the first activity
PHONE_CLOCK, WATCH_CLOCK = 252_207_666_810_782, 90_426_708_196_806
RATES = {("phone", "accel"): 50.0, ("phone", "gyro"): 25.0, ("watch", "accel"): 20.0, ("watch", "gyro"): 20.0}
#: (device, sensor) -> the constant value of its y and z axes, so that every output channel is identifiable
LEVEL = {("phone", "accel"): 9.8, ("phone", "gyro"): 0.1, ("watch", "accel"): 9.7, ("watch", "gyro"): 0.2}


def stream(subject, code, device, sensor, start_s, seconds, x=None, gap=None):
    """Rows of one stream: ``x(t)`` (default 0) on the x axis, the stream's level on y and z.

    ``gap`` = (from, to) in seconds leaves out the samples in between.
    """
    rate = RATES[(device, sensor)]
    t = np.arange(int(seconds * rate)) / rate
    if gap is not None:
        t = t[(t < gap[0]) | (t >= gap[1])]
    clock = PHONE_CLOCK if device == "phone" else WATCH_CLOCK
    values = x(t) if x is not None else np.zeros_like(t)
    level = LEVEL[(device, sensor)]
    return [
        f"{subject},{code},{clock + round((start_s + ti) * 1e9)},{xi:.6f},{level},{level};"
        for ti, xi in zip(t, values, strict=True)
    ]


def write(root, subject, rows, name=None):
    """Write one file per stream; ``name`` maps a (device, sensor) to the device in the file name (swaps)."""
    for (device, sensor), lines in rows.items():
        label = (name or {}).get((device, sensor), device)
        folder = root / "wisdm-dataset" / "raw" / label / sensor
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"data_{subject}_{sensor}_{label}.txt").write_text("\n".join(lines) + "\n")


def recording(subject, code, start_s, seconds, **kwargs):
    """All four streams of one activity, with ``kwargs`` (x, gap) applied to the streams named by their keys."""
    return {key: stream(subject, code, *key, start_s, seconds, **kwargs.get("_".join(key), {})) for key in RATES}


def merge(*recordings):
    return {key: [row for r in recordings for row in r[key]] for key in RATES}


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "extracted"
    alias = {"x": lambda t: 5.0 * np.sin(2 * np.pi * 15.0 * t)}  # above the 10 Hz Nyquist frequency of 20 Hz
    slow = {"x": lambda t: np.sin(2 * np.pi * 2.0 * t)}  # well inside the band
    write(root, "1600", merge(
        recording("1600", "A", 0.0, 20.0, phone_accel=alias),
        recording("1600", "B", 30.0, 20.0, phone_accel=slow, watch_gyro={"gap": (8.0, 10.0)}),
    ))  # fmt: skip
    # 1637: the files named "phone" hold the watch's recordings and the other way round
    swapped = recording("1637", "A", 0.0, 10.0)
    write(root, "1637", swapped, name={k: "watch" if k[0] == "phone" else "phone" for k in RATES})
    # 1629: every recording appears twice in its files
    twice = recording("1629", "A", 0.0, 10.0)
    write(root, "1629", {k: v + v for k, v in twice.items()})
    # 1616: no watch gyroscope file at all
    write(root, "1616", {k: v for k, v in recording("1616", "A", 0.0, 10.0).items() if k != ("watch", "gyro")})
    return root


@pytest.fixture
def ds(raw, home):
    return wisdm19.WISDM19(home=home).build(root=raw, strict=False)


def channel(ds, session, name):
    return session.data[:, ds.channel_names.index(name)]


def sessions(ds, subject, code):
    return [s for s in ds.sessions if s.subject == subject and s.meta["activity_code"] == code]


def test_subjects_without_all_four_streams_are_dropped(ds):
    assert ds.subjects == ["1600", "1629", "1637"]
    assert ds.fs == 20.0


def test_fast_streams_are_low_pass_filtered_before_resampling(ds):
    (walking,) = sessions(ds, "1600", "A")
    x = channel(ds, walking, "pocket.acc.x")
    # a 15 Hz sine of amplitude 5 at 50 Hz would alias to 5 Hz at 20 Hz with most of its amplitude (up to 4.8 here);
    # the filter removes it, apart from a transient at the very edges of the recording
    assert np.abs(x[20:-20]).max() < 0.02
    assert np.abs(x).max() < 1.0
    np.testing.assert_allclose(channel(ds, walking, "pocket.acc.y"), 9.8, rtol=1e-6)


def test_signals_in_the_band_keep_their_amplitude(ds):
    first = sessions(ds, "1600", "B")[0]
    x = channel(ds, first, "pocket.acc.x")
    expected = np.sin(2 * np.pi * 2.0 * np.arange(len(x)) / ds.fs)  # the grid starts with the phone's first sample
    np.testing.assert_allclose(x[20:-20], expected[20:-20], atol=0.01)


def test_gaps_over_a_second_split_the_session(ds):
    pieces = sessions(ds, "1600", "B")
    assert [s.meta["segment"] for s in pieces] == ["0", "1"]
    assert all(len(s) >= 2.0 * ds.fs for s in pieces)
    lengths = [len(s) / ds.fs for s in pieces]
    assert 7.5 < lengths[0] <= 8.0 and 9.5 < lengths[1] <= 10.0, lengths


def test_swapped_phone_and_watch_files_are_swapped_back(ds):
    (s,) = sessions(ds, "1637", "A")
    np.testing.assert_allclose(channel(ds, s, "pocket.acc.y"), LEVEL[("phone", "accel")], rtol=1e-6)
    np.testing.assert_allclose(channel(ds, s, "wrist_dominant.acc.y"), LEVEL[("watch", "accel")], rtol=1e-6)
    np.testing.assert_allclose(channel(ds, s, "pocket.gyro.z"), LEVEL[("phone", "gyro")], rtol=1e-6)


def test_duplicated_recordings_are_read_once(ds):
    (once,) = sessions(ds, "1637", "A")
    (twice,) = sessions(ds, "1629", "A")
    assert len(twice) == len(once)
    assert ds.classes[twice.labels[0]] == "walking"


def test_lowpass_leaves_slow_streams_alone():
    t = np.arange(100) / 20.0
    x = np.random.default_rng(0).standard_normal((100, 3))
    assert wisdm19._lowpass(t, x, 20.0) is x
    t50 = np.arange(500) / 50.0
    out = wisdm19._lowpass(t50, np.sin(2 * np.pi * 15.0 * t50)[:, None], 20.0)
    assert np.abs(out[50:-50]).max() < 0.01
