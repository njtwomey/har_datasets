"""The NaN contract of the transforms: a missing value never spreads silently.

Transforms that combine samples over time refuse non-finite values and say how to fill them; transforms that work
sample by sample keep a NaN in its own sample. Features of windows with NaN warn (see features/test_base.py).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from har_datasets.core.dataset import HARDataset
from har_datasets.transforms import (
    Scale,
    add_jerk,
    add_magnitude,
    add_tilt,
    clip,
    detrend,
    filter_signal,
    interpolate_missing,
    make_multiscale_windows,
    median_filter,
    normalise,
    resample,
    rotate,
    separate_gravity,
    vertical_horizontal,
)
from har_datasets.transforms.orientation import cube_rotations

#: transforms that combine samples over time: one NaN would spread over its neighbours, session or subject
COMBINING = {
    "filter_signal": lambda d: filter_signal(d, 5.0),
    "median_filter": median_filter,
    "detrend": detrend,
    "normalise": normalise,
    "normalise per subject": lambda d: normalise(d, scope="subject"),
    "separate_gravity": separate_gravity,
    "resample": lambda d: resample(d, 25.0),
    "add_jerk": add_jerk,
    "vertical_horizontal": vertical_horizontal,
    "add_tilt": add_tilt,
    "multi-scale windows with their own rate": lambda d: make_multiscale_windows(d, 1.0, [1, Scale(size=4, fs=25)]),
}
#: transforms that work sample by sample
SAMPLEWISE = {
    "clip": lambda d: clip(d, -5.0, 5.0),
    "add_magnitude": add_magnitude,
    "rotate": lambda d: rotate(d, cube_rotations()[5]),
}


def _with_nan(ds: HARDataset) -> HARDataset:
    data = ds.sessions[0].data.copy()
    data[100, 0] = np.nan  # wrist_right.acc.x
    return replace(ds, sessions=(replace(ds.sessions[0], data=data), *ds.sessions[1:]))


@pytest.mark.parametrize("name", COMBINING)
def test_transforms_that_combine_samples_refuse_nan(dataset, name):
    with pytest.raises(ValueError, match=r"session 0 \(subject 0\) .*wrist_right.acc.x.*interpolate_missing"):
        COMBINING[name](_with_nan(dataset))
    COMBINING[name](interpolate_missing(_with_nan(dataset)))  # once filled, they run


@pytest.mark.parametrize("name", SAMPLEWISE)
def test_samplewise_transforms_keep_nan_in_its_sample(dataset, name):
    out = SAMPLEWISE[name](_with_nan(dataset))
    rows = [np.flatnonzero(np.isnan(s.data).any(axis=1)).tolist() for s in out.sessions]
    assert rows == [[100]] + [[]] * (len(out.sessions) - 1)


def test_transforms_skip_the_check_for_channels_they_do_not_touch(dataset):
    out = filter_signal(_with_nan(dataset), 5.0, modalities=["gyro"])  # the NaN is in an accelerometer
    assert np.isnan(out.sessions[0].data).sum() == 1
