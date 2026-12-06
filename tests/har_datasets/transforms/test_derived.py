from __future__ import annotations

import numpy as np
import pytest

from har_datasets import transforms as T


def test_derived_channels(dataset):
    mag = T.add_magnitude(dataset)
    assert {"wrist_right.acc.norm", "wrist_right.gyro.norm", "chest.acc.norm"} <= set(mag.channel_names)
    jerk = T.add_jerk(dataset)
    assert "chest.acc.dz" in jerk.channel_names
    sep = T.separate_gravity(dataset)
    assert {c.modality for c in sep.channels} == {"gyro", "acc_body", "acc_grav"}
    grav = sep.select(["chest.acc_grav.z"]).sessions[0].data
    assert np.median(grav) == pytest.approx(9.81, abs=0.2)


def test_magnitude_and_jerk_values(dataset):
    acc = [dataset.channel_names.index(f"wrist_right.acc.{a}") for a in "xyz"]
    data = dataset.sessions[0].data.astype(np.float64)
    for order, axis, expected in [
        (2, "norm", np.linalg.norm(data[:, acc], axis=1)),
        (1, "norm1", np.abs(data[:, acc]).sum(axis=1)),
        ("inf", "norminf", np.abs(data[:, acc]).max(axis=1)),
    ]:
        out = T.add_magnitude(dataset, modalities=["acc"], order=order)
        column = out.sessions[0].data[:, out.channel_names.index(f"wrist_right.acc.{axis}")]
        np.testing.assert_allclose(column, expected, rtol=1e-6)
    jerk = T.add_jerk(dataset)
    dx = jerk.sessions[0].data[:, jerk.channel_names.index("wrist_right.acc.dx")]
    np.testing.assert_allclose(dx, np.diff(data[:, acc[0]], prepend=data[0, acc[0]]) * dataset.fs, rtol=1e-5, atol=1e-4)
    assert dx[0] == 0 and jerk.channels[jerk.channel_names.index("wrist_right.acc.dx")].unit.endswith("/s")
