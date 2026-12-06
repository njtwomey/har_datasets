"""Statistics of the locally prepared datasets against committed values (marker ``local_data``).

Each dataset is checked only where it is prepared in the data home (``HAR_DATA_HOME``, else the nearest
``.data_caches``), so the test is skipped on machines without the data. It catches a conversion that changed
without anyone noticing: a dataset short of sessions after an interrupted build, a stale processed copy, a builder
edit that moves samples or labels, a unit slip.

After a deliberate change to a builder (with a new builder version), prepare the dataset again and update the
committed values with::

    HAR_UPDATE_GOLDEN=1 uv run pytest -m local_data tests/har_datasets/datasets/catalogue/test_golden_statistics.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

import har_datasets as hd
from har_datasets.datasets.registry import get_builder

GOLDEN = Path(__file__).with_name("golden_statistics.json")
#: classes during which the sensors are (nearly) still, so that |acc| is gravity alone
STATIC = frozenset({"sitting", "standing", "lying", "lying_back", "lying_side", "lying_left", "lying_right",
                    "computer_work", "watching_tv", "sitting_feet_up"})  # fmt: skip
#: m/s^2; the range of the median |acc| of every accelerometer during the static classes
GRAVITY_RANGE = (9.3, 10.6)
#: accelerometers that read outside GRAVITY_RANGE, as their dataset's notes document
OFF_GRAVITY = {("opportunity", "ankle_right")}  # the right shoe reads 0.89-0.93 g for every subject

NAMES = [n for n in hd.list_datasets() if n != "synthetic"]


def statistics(ds: hd.HARDataset) -> dict[str, object]:
    """What the committed values record: sizes and the seconds of every class of every task."""

    def seconds(classes: tuple[str, ...], codes: list[np.ndarray]) -> dict[str, float]:
        counts = np.bincount(np.concatenate(codes).astype(np.int64) + 1, minlength=len(classes) + 1)
        return {name: round(float(n) / ds.fs, 2) for name, n in zip(("<unlabelled>", *classes), counts, strict=True)}

    out: dict[str, object] = {
        "fs": ds.fs,
        "subjects": ds.subjects,
        "sessions": len(ds.sessions),
        "samples": ds.n_samples,
        "seconds": seconds(ds.classes, [s.labels for s in ds.sessions]),
    }
    if ds.tasks:
        out["task_seconds"] = {k: seconds(c, [s.tasks[k] for s in ds.sessions]) for k, c in ds.tasks.items()}
    return out


def static_gravity(ds: hd.HARDataset) -> dict[str, float]:
    """The median |acc| (m/s^2) of every tri-axial accelerometer during the static classes, by placement."""
    static = [i for i, c in enumerate(ds.classes) if c in STATIC]
    out = {}
    for placement in sorted({c.placement for c in ds.channels if c.modality == "acc"}):
        idx = [ds.channel_names.index(f"{placement}.acc.{a}") for a in "xyz"]
        norms = [np.linalg.norm(s.data[np.isin(s.labels, static)][:, idx].astype(np.float64), axis=1)
                 for s in ds.sessions]  # fmt: skip
        values = np.concatenate(norms)
        if len(values):
            out[placement] = float(np.median(values))
    return out


@pytest.fixture(scope="module")
def golden() -> dict[str, dict[str, object]]:
    return json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}


@pytest.mark.local_data
@pytest.mark.parametrize("name", NAMES)
def test_prepared_dataset_matches_its_statistics(name, golden):
    builder = get_builder(name)
    if not (builder.processed_dir / "dataset.json").exists():
        pytest.skip(f"{name} is not prepared in {builder.processed_dir.parent}")
    assert builder.is_prepared(), f"the processed copy of {name} is out of date: run har prepare {name}"
    ds = builder.prepare()
    assert ds.info == builder.info and dict(ds.splits) == dict(builder.info.splits)
    for split, held_out in ds.splits.items():
        assert set(held_out) <= set(ds.subjects), f"split {split!r} names subjects the data does not have"
    assert len(ds.subjects) == builder.info.n_subjects

    stats = statistics(ds)
    if os.environ.get("HAR_UPDATE_GOLDEN"):
        current = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
        current[name] = stats
        GOLDEN.write_text(json.dumps(dict(sorted(current.items())), indent=1) + "\n")
    else:
        assert name in golden, f"no committed statistics for {name}: see this module's docstring"
        expected = golden[name]
        for key in ("fs", "subjects", "sessions", "samples"):
            assert stats[key] == expected[key], key
        assert stats["seconds"] == pytest.approx(expected["seconds"], abs=0.011)
        assert stats.get("task_seconds", {}).keys() == expected.get("task_seconds", {}).keys()
        for task, seconds in expected.get("task_seconds", {}).items():
            assert stats["task_seconds"][task] == pytest.approx(seconds, abs=0.011)

    for placement, value in static_gravity(ds).items():
        if (name, placement) not in OFF_GRAVITY:
            lo, hi = GRAVITY_RANGE
            assert lo <= value <= hi, f"{placement}: static |acc| {value:.2f} m/s^2"
