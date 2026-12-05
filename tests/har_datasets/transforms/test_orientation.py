from __future__ import annotations

import numpy as np

from har_datasets.transforms import add_tilt, vertical_horizontal


def test_vertical_horizontal_is_rotation_invariant(dataset):
    out = vertical_horizontal(dataset, keep=False)
    names = out.channel_names
    assert "chest.acc.vertical" in names and "chest.acc.horizontal" in names
    assert "chest.acc.x" not in names
    # rotate the accelerometer about a random axis: the derived channels should not change
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    acc = [dataset.channel_names.index(f"chest.acc.{a}") for a in "xyz"]
    data = dataset.sessions[0].data.copy()
    data[:, acc] = data[:, acc] @ rot.T
    from dataclasses import replace

    rotated = replace(dataset, sessions=(replace(dataset.sessions[0], data=data), *dataset.sessions[1:]))
    again = vertical_horizontal(rotated, keep=False)
    i = names.index("chest.acc.vertical")
    np.testing.assert_allclose(again.sessions[0].data[:, i], out.sessions[0].data[:, i], atol=1e-3)


def test_tilt_channels(dataset):
    out = add_tilt(dataset)
    assert {"chest.tilt.pitch", "chest.tilt.roll"} <= set(out.channel_names)
    i = out.channel_names.index("chest.tilt.pitch")
    assert np.abs(out.sessions[0].data[:, i]).max() <= np.pi / 2 + 1e-6
