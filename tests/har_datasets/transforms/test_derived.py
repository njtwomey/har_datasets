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
