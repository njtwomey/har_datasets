from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from har_datasets.transforms import resample
from har_datasets.transforms.resample import resample_session, resampled_length


def test_resample_session_keeps_binary_columns_and_finds_nearest_samples():
    rng = np.random.default_rng(0)
    data = np.column_stack([rng.standard_normal(300), (np.arange(300) // 7) % 2]).astype(np.float32)
    for fs_out in (20.0, 32.0, 100.0, 51.2):
        out, nearest = resample_session(data, 50.0, fs_out, binary=[1])
        assert len(out) == len(nearest) == int(np.ceil(300 * fs_out / 50.0))
        wanted = np.minimum(np.arange(len(out)) * 50.0 / fs_out, 299)  # where each new sample falls in the old
        assert (np.abs(nearest - wanted) <= 0.5 + 1e-9).all()
        np.testing.assert_array_equal(out[:, 1], data[nearest, 1])
        assert set(np.unique(out[:, 1]).tolist()) == {0.0, 1.0}
    same, nearest = resample_session(data, 50.0, 50.0)
    assert same is data and nearest.tolist() == list(range(300))


def test_resample_moves_labels_and_binary_channels_to_the_nearest_sample(binary_ds):
    out = resample(binary_ds, 20.0)
    s, r = binary_ds.sessions[0], out.sessions[0]
    nearest = np.minimum(np.round(np.arange(len(r)) * 2.5).astype(int), len(s) - 1)
    np.testing.assert_array_equal(r.labels, s.labels[nearest])
    np.testing.assert_array_equal(r.data[:, 3], s.data[nearest, 3])
    assert out.fs == 20.0 and len(r) == 1200


def test_resample_refuses_non_finite_signals(binary_ds):
    data = binary_ds.sessions[0].data.copy()
    data[10, 3] = np.nan  # a binary channel takes the nearest sample: its NaN cannot spread
    ok = replace(binary_ds, sessions=(replace(binary_ds.sessions[0], data=data),))
    assert np.isnan(resample(ok, 25.0).sessions[0].data[:, 3]).sum() == 1
    data[10, 0] = np.nan
    bad = replace(binary_ds, sessions=(replace(binary_ds.sessions[0], data=data),))
    with pytest.raises(
        ValueError, match=r"resample: session 0 \(subject 1\) of binary .*wrist.acc.x.*interpolate_missing"
    ):
        resample(bad, 25.0)


@pytest.mark.parametrize(("fs_in", "fs_out"), [(50, 20), (50, 10), (100, 33), (20, 50), (50, 50)])
def test_resampled_length_is_what_resample_session_makes(fs_in, fs_out):
    for n in (1, 2, 7, 100, 101, 999):
        assert resampled_length(n, fs_in, fs_out) == len(resample_session(np.zeros((n, 2)), fs_in, fs_out)[0])
