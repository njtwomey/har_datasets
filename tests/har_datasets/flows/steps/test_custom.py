from __future__ import annotations

import importlib
import os
import sys
import time

import numpy as np

from har_datasets.core.dataset import HARDataset
from har_datasets.core.fingerprint import derive
from har_datasets.flows import Apply


def double_acc(ds: HARDataset, factor: float = 2.0) -> HARDataset:
    """A custom step used through Apply."""
    idx = [i for i, c in enumerate(ds.channels) if c.modality == "acc"]

    def fn(data: np.ndarray) -> np.ndarray:
        out = data.copy()
        out[:, idx] *= factor
        return out

    return ds.map_sessions(fn)


def test_apply_scales_and_versions(dataset):
    a = Apply(function=f"{__name__}:double_acc", params={"factor": 3.0})
    out = a.apply(dataset)
    i = dataset.channel_names.index("chest.acc.x")
    np.testing.assert_allclose(out.sessions[0].data[:, i], 3 * dataset.sessions[0].data[:, i], rtol=1e-6)
    bumped = a.model_copy(update={"version": "2"}).apply(dataset)
    assert bumped.fingerprint != out.fingerprint


def test_apply_keys_follow_the_function_source(tmp_path, monkeypatch):
    module = tmp_path / "my_steps.py"
    module.write_text("def step(ds):\n    return ds\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    step = Apply(function="my_steps:step")
    first = derive("r", step)
    assert derive("r", step) == first and "code" not in step.model_dump_json()  # the JSON is unchanged
    module.write_text("def step(ds):\n    return ds  # changed\n")
    later = time.time() + 5
    os.utime(module, (later, later))
    assert derive("r", step) != first
    sys.modules.pop("my_steps", None)


class Scale:
    """A class step: constructed with init_params, called with params."""

    def __init__(self, factor: float = 2.0) -> None:
        self.factor = factor

    def __call__(self, ds: HARDataset, modality: str = "acc") -> HARDataset:
        return double_acc(ds, self.factor) if modality == "acc" else ds

    def transform(self, ds: HARDataset) -> HARDataset:
        return double_acc(ds, -self.factor)


def test_apply_takes_a_function_a_class_or_a_path(dataset):
    import functools

    i = dataset.channel_names.index("chest.acc.x")
    x = dataset.sessions[0].data[:, i]
    by_path = Apply(function=f"{__name__}:double_acc", params={"factor": 3.0})
    by_function = Apply(function=double_acc, params={"factor": 3.0})
    by_partial = Apply(function=functools.partial(double_acc, factor=3.0))
    assert by_function == by_partial and by_function.function == f"{__name__}.double_acc"  # the import path
    assert by_path.apply(dataset).fingerprint != by_function.apply(dataset).fingerprint  # another path, another key
    by_class = Apply(function=Scale, init_params={"factor": 3.0})
    assert by_class.function == f"{__name__}.Scale"
    assert Apply.model_validate_json(by_class.model_dump_json()) == by_class
    for step in (by_function, by_class, Apply(function=functools.partial(Scale, factor=3.0))):
        np.testing.assert_allclose(step.apply(dataset).sessions[0].data[:, i], 3 * x, rtol=1e-6)
    method = Apply(function=Scale, init_params={"factor": 3.0}, method="transform")
    np.testing.assert_allclose(method.apply(dataset).sessions[0].data[:, i], -3 * x, rtol=1e-6)
    assert (
        Apply(function=Scale, params={"modality": "gyro"}).apply(dataset).fingerprint
        != by_class.apply(dataset).fingerprint
    )


def test_apply_refuses_what_has_no_import_path(dataset):
    import functools

    import pytest

    with pytest.raises(TypeError, match="lambda"):
        Apply(function=lambda ds: ds)

    def local(ds: HARDataset) -> HARDataset:
        return ds

    with pytest.raises(TypeError, match="inside a function"):
        Apply(function=local)
    with pytest.raises(TypeError, match="keyword arguments only"):
        Apply(function=functools.partial(double_acc, dataset))
    with pytest.raises(TypeError, match="init_params and method are for classes"):
        Apply(function=double_acc, init_params={"factor": 2.0}).apply(dataset)


# ---------------------------------------------------------------- golden keys
