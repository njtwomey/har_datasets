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


# ---------------------------------------------------------------- golden keys
