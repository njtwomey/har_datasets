"""The Daphnet FoG builder on tiny run files in the published format (no network)."""

from __future__ import annotations

import numpy as np
import pytest

from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.catalogue import daphnet_fog

N = 400


def run_file(tmp_path, acc, labels=None):
    """A run file: time (ms, rounded like the published files), 9 acceleration columns (mg), the label."""
    d = tmp_path / "dataset"
    d.mkdir(exist_ok=True)
    t = np.floor(np.arange(N) * 1000.0 / 64.0)
    labels = np.ones(N) if labels is None else labels
    path = d / "S01R01.txt"
    np.savetxt(path, np.column_stack([t, acc, labels]), fmt="%g")
    return path


def test_a_piece_where_one_sensor_never_has_a_valid_row_is_dropped(tmp_path):
    acc = np.full((N, 9), 1000.0)
    acc[0:100, 0:3] = 0  # ankle not streaming for 100 samples (> 1 s: cut)
    acc[100:140, 3:6] = 0  # thigh not streaming for 40 samples (<= 1 s: kept, to be filled)
    acc[140:300, 6:9] = 0  # lower back not streaming for 160 samples (cut)
    # rows 100-139 lie between two cuts and have no valid thigh row: nothing to interpolate from
    sessions = list(daphnet_fog._sessions(run_file(tmp_path, acc)))
    assert [len(s.data) for s in sessions] == [100]
    np.testing.assert_allclose(sessions[0].data, GRAVITY)


def test_sessions_start_and_end_on_rows_where_every_sensor_is_valid(tmp_path):
    acc = np.full((N, 9), 1000.0)
    acc[:5, 3:6] = 0  # the thigh starts streaming 5 samples late
    acc[200:210, 0:3] = 0  # a short ankle dropout inside: interpolated
    acc[250, 0] = 13144.0  # a corrupted packet: interpolated
    acc[-3:, 6:9] = 0  # the lower back stops 3 samples early
    (s,) = daphnet_fog._sessions(run_file(tmp_path, acc))
    assert len(s.data) == N - 5 - 3
    np.testing.assert_allclose(s.data, GRAVITY)
    np.testing.assert_allclose(s.t, np.floor(np.arange(5, N - 3) * 1000.0 / 64.0) / 1000.0)


def test_builder_checks_the_rate(tmp_path, home):
    run_file(tmp_path, np.full((N, 9), 1000.0), labels=np.r_[np.zeros(100), np.ones(N - 100)])
    ds = daphnet_fog.DaphnetFoG(home=home).build(root=tmp_path, strict=False)
    assert ds.fs == 64.0 and ds.subjects == ["S01"] and len(ds.sessions[0]) == N
    assert (ds.sessions[0].labels[:100] == -1).all() and ds.classes[ds.sessions[0].labels[-1]] == "walking"


@pytest.mark.parametrize("rate", [60.0, 128.0])
def test_a_file_at_another_rate_is_refused(tmp_path, home, rate):
    path = run_file(tmp_path, np.full((N, 9), 1000.0))
    data = np.loadtxt(path)
    data[:, 0] = np.floor(np.arange(N) * 1000.0 / rate)
    np.savetxt(path, data, fmt="%g")
    with pytest.raises(ValueError, match="not sampled at 64 Hz"):
        daphnet_fog.DaphnetFoG(home=home).build(root=tmp_path, strict=False)
