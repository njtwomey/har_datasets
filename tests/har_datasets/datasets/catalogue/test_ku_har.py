"""The KU-HAR builder on tiny raw recordings in the published format (no network)."""

from __future__ import annotations

import numpy as np
import pytest

from har_datasets.datasets.catalogue import ku_har

GYRO = (0.3, 0.4, 0.5)


def num(v):
    """A number as the CSV writes it (full precision)."""
    return repr(float(v))


def acc_x(t):
    return np.sin(2 * np.pi * t)


def rows(t_acc, t_gyro):
    """Rows of a recording: acc time and x/y/z (x a 1 Hz sine of the true time), then gyro time and x/y/z."""
    n = max(len(t_acc), len(t_gyro))
    out = []
    for i in range(n):
        a = f"{num(t_acc[i])},{num(acc_x(t_acc[i]))},0.1,0.2" if i < len(t_acc) else ",,,"
        g = f"{num(t_gyro[i])},{GYRO[0]},{GYRO[1]},{GYRO[2]}" if i < len(t_gyro) else ",,,"
        out.append(f"{a},{g}")
    return out


def write(root, folder, name, lines):
    path = root / "1.Raw_time_domian_data" / folder / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "extracted"
    t = np.round(4.5 + np.arange(500) / 100.0, 6)  # 5 s at 100 Hz
    tg = np.round(t + 0.009, 6)
    lines = rows(t, tg)
    gyro_part = [line.split(",", 4)[4] for line in lines]
    # samples 200-202 delivered in one batch: they carry the first one's time but the values of their true times
    for k in (201, 202):
        lines[k] = f"{num(t[200])},{num(acc_x(t[k]))},0.1,0.2,{gyro_part[k]}"
    # a sample 60 ms behind the samples before it, with a value far off the signal
    lines.insert(301, f"{num(t[300] - 0.06)},50.0,50.0,50.0,{gyro_part[300]}")
    lines.insert(50, lines[49])  # sample-and-hold: an exact repeat of the row before
    # four trailing rows without gyroscope values
    lines += [f"{num(4.5 + k / 100.0)},{num(acc_x(4.5 + k / 100.0))},0.1,0.2,,,," for k in range(500, 504)]
    write(root, "0.Stand", "1001_A_1", lines)
    # a byte-identical copy filed as another trial is dropped
    write(root, "0.Stand", "1001_A_2", lines)
    # both clocks reset: the 2 s before the reset are discarded
    before = np.round(50.0 + np.arange(200) / 100.0, 6)
    after = np.round(np.arange(500) / 100.0, 6)
    write(root, "11.Walk", "1002_L_1", rows(np.r_[before, after], np.r_[before, after] + 0.004))
    # only one clock resets: the alignment of the streams is unknown, so the recording is skipped
    write(root, "11.Walk", "1003_L_1", rows(np.r_[before, after], np.r_[before, before[-1] + 0.01 + after]))
    # a 2 s gap in both streams splits the recording
    gap = np.round(np.r_[np.arange(300), np.arange(500, 800)] / 100.0, 6)
    write(root, "11.Walk", "1004_L_1", rows(gap, gap + 0.003))
    return root


@pytest.fixture
def ds(raw, home):
    return ku_har.KUHAR(home=home).build(root=raw, strict=False)


def by_subject(ds, subject):
    return [s for s in ds.sessions if s.subject == subject]


def test_recordings_become_uniform_100_hz_sessions(ds):
    assert ds.fs == 100.0 and ds.subjects == ["1001", "1002", "1004"]
    (s,) = by_subject(ds, "1001")  # the duplicate file is dropped
    assert s.meta == {"file": "1001_A_1", "trial": "1", "part": "0"}
    assert ds.classes[s.labels[0]] == "standing" and (s.labels == s.labels[0]).all()
    # the grid spans the time both streams have data: from the gyroscope's first sample to its last one (the acc
    # rows after it have no gyroscope values)
    lo, hi = 4.509, 4.509 + 499 / 100.0
    assert len(s) == int(np.floor((hi - lo) * 100 + 1e-9)) + 1
    x = s.data[:, ds.channel_names.index("waist.acc_body.x")]
    # repeated rows, the batch and the out-of-order sample leave the 1 Hz sine as it was
    np.testing.assert_allclose(x, acc_x(lo + np.arange(len(s)) / 100.0), atol=2e-3)
    np.testing.assert_allclose(s.data[:, 3:], np.tile(GYRO, (len(s), 1)), rtol=1e-6)


def test_a_clock_reset_in_both_streams_discards_what_came_before(ds):
    (s,) = by_subject(ds, "1002")
    assert len(s) == 499  # from 0.004 s (gyro) to 4.99 s (acc)
    x = s.data[:, ds.channel_names.index("waist.acc_body.x")]
    np.testing.assert_allclose(x, acc_x(0.004 + np.arange(len(s)) / 100.0), atol=2e-3)


def test_long_gaps_split_a_recording(ds):
    parts = by_subject(ds, "1004")
    assert [p.meta["part"] for p in parts] == ["0", "1"]
    assert [len(p) for p in parts] == [299, 299]  # 0.003-2.99 s and 5.003-7.99 s
