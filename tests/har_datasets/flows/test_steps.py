from __future__ import annotations

import numpy as np
import pytest

from har_datasets.core.dataset import HARDataset
from har_datasets.flows import (
    AddTilt,
    Apply,
    Clip,
    Detrend,
    DropUnlabelled,
    Exclude,
    Filter,
    Flow,
    Highpass,
    Interpolate,
    Lowpass,
    MedianFilter,
    Normalise,
    Rename,
    Resample,
    Trim,
    VerticalHorizontal,
    Window,
)


def double_acc(ds: HARDataset, factor: float = 2.0) -> HARDataset:
    """A custom step used through Apply."""
    idx = [i for i, c in enumerate(ds.channels) if c.modality == "acc"]

    def fn(data: np.ndarray) -> np.ndarray:
        out = data.copy()
        out[:, idx] *= factor
        return out

    return ds.map_sessions(fn)


ALL_STEPS = [
    Exclude(modalities=["gyro"]),
    Rename(mapping={"chest.acc.x": "upper_back.acc.x"}),
    Filter(min_duration=1.0),
    Interpolate(max_gap=0.5),
    Clip(low=-50, high=50, modalities=["acc"]),
    Trim(start=0.5, end=0.5),
    DropUnlabelled(max_gap=2.0),
    Lowpass(cutoff=10),
    Highpass(cutoff=0.1, modalities=["gyro"]),
    MedianFilter(kernel=0.1),
    Detrend(type="constant", modalities=["gyro"]),
    Normalise(scope="subject"),
    VerticalHorizontal(),
    AddTilt(),
    Apply(function=f"{__name__}:double_acc", params={"factor": 3.0}),
]


@pytest.mark.parametrize("step", ALL_STEPS, ids=lambda s: s.kind)
def test_every_step_applies_and_roundtrips(dataset, step):
    out = step.apply(dataset)
    assert isinstance(out, HARDataset)
    assert out.fingerprint is not None and out.fingerprint != dataset.fingerprint
    assert all(np.isfinite(s.data).all() for s in out.sessions)
    flow = Flow(steps=[Resample(fs=25), step], window=Window(size=2, step=1))
    assert Flow.model_validate_json(flow.model_dump_json()) == flow
    assert len(flow(dataset)) > 0


def test_apply_scales_and_versions(dataset):
    a = Apply(function=f"{__name__}:double_acc", params={"factor": 3.0})
    out = a.apply(dataset)
    i = dataset.channel_names.index("chest.acc.x")
    np.testing.assert_allclose(out.sessions[0].data[:, i], 3 * dataset.sessions[0].data[:, i], rtol=1e-6)
    bumped = a.model_copy(update={"version": "2"}).apply(dataset)
    assert bumped.fingerprint != out.fingerprint


def test_exclude_and_rename_errors(dataset):
    assert Exclude().apply(dataset).channel_names == dataset.channel_names
    with pytest.raises(KeyError):
        Rename(mapping={"nope.acc.x": "wrist.acc.x"}).apply(dataset)
    with pytest.raises(ValueError, match="duplicate"):
        Rename(mapping={"chest.acc.x": "chest.acc.y"}).apply(dataset)
