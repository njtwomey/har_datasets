"""The shared NTNU parser (HARTH, HAR70+, NTNU-HAR-children) on tiny CSVs in the published format (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.catalogue import _ntnu

T0 = pd.Timestamp("2019-01-12 00:00:00")


def reference_read(path):
    """The former reader: the C engine, timestamps parsed from text."""
    df = pd.read_csv(path, usecols=["timestamp", *_ntnu.COLUMNS, "label"], engine="c")
    ns = pd.to_datetime(df["timestamp"], format="ISO8601").to_numpy("datetime64[ns]").astype(np.int64)
    t = (ns - ns[0]) / 1e9
    data = df[list(_ntnu.COLUMNS)].to_numpy(np.float64) * GRAVITY
    labels = df["label"].to_numpy(np.int64)
    if (np.diff(t) < 0).any():
        order = np.argsort(t, kind="stable")
        t, data, labels = t[order], data[order], labels[order]
    return t, data, labels


def write(path, seconds, whole_seconds_bare=False):
    stamps = [T0 + pd.Timedelta(seconds=float(s)) for s in seconds]
    text = [str(s) if whole_seconds_bare else s.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] for s in stamps]
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"index": np.arange(len(seconds)), "timestamp": text})  # an extra column, as in some files
    for c in _ntnu.COLUMNS:
        df[c] = np.round(rng.normal(size=len(seconds)), 6)
    df["label"] = np.where(np.asarray(seconds) < 3.0, 1, 6)
    df.to_csv(path, index=False)
    return path


SECONDS = np.r_[np.arange(0, 2, 0.02), np.arange(2.5, 5, 0.02), np.arange(7, 9, 0.02)]  # gaps of 0.5 s and 2 s


@pytest.mark.parametrize("whole_seconds_bare", [False, True])  # "...00:00:01" with no fraction, or ".000"
def test_read_csv_matches_the_former_reader(tmp_path, whole_seconds_bare):
    seconds = SECONDS.copy()
    seconds[[10, 11]] = seconds[[11, 10]]  # two rows out of order
    path = write(tmp_path / "S001.csv", np.round(seconds, 2), whole_seconds_bare)
    got, expected = _ntnu.read_csv(path), reference_read(path)
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    assert np.all(np.diff(got[0]) > 0)


def test_sessions_split_at_long_gaps(tmp_path):
    path = write(tmp_path / "S001.csv", np.round(np.r_[SECONDS, SECONDS[-1]], 2))  # and a duplicate timestamp
    sessions = list(_ntnu.sessions(path, "S001"))
    assert [s.meta["segment"] for s in sessions] == ["0", "1"]
    assert len(sessions[0].data) == 250 and sessions[1].meta["offset_s"] == "7.00"
    np.testing.assert_array_equal(np.unique(sessions[0].labels), [1, 6])
