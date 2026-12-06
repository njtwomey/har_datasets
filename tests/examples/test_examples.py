"""Every script in examples/ runs, on the small synthetic dataset with small settings."""

from __future__ import annotations

import importlib.util
import runpy
import sys
from pathlib import Path

import pytest

from har_datasets.datasets import registry

EXAMPLES = Path(__file__).parents[2] / "examples"

#: the options that make each example quick (every example must be listed)
QUICK: dict[str, list[str]] = {
    "quickstart": ["--dataset", "synthetic", "--protocol", "kfold-2", "--n-estimators", "5"],
    "flows": ["--dataset", "synthetic"],
    "features": ["--dataset", "synthetic", "--protocol", "kfold-2", "--n-estimators", "5"],
    "sklearn_interop": ["--dataset", "synthetic", "--max-iter", "5"],
    "tuning": ["--dataset", "synthetic", "--strategy", "kfold-2"],
    "cross_dataset": ["--train", "synthetic", "--test", "synthetic_tasks", "--sites", '["wrist"]'],
    "custom_dataset": [],
    "deep_learning": ["--dataset", "synthetic", "--epochs", "1"],
}
NEEDS = {"deep_learning": "lightning"}


def test_every_example_is_run():
    assert sorted(p.stem for p in EXAMPLES.glob("*.py")) == sorted(QUICK)


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(QUICK))
def test_example_runs(name, home, dataset, monkeypatch, capsys, tmp_path):
    from tests.conftest import MultiTaskBuilder

    if name in NEEDS and importlib.util.find_spec(NEEDS[name]) is None:
        pytest.skip(f"needs {NEEDS[name]}")
    monkeypatch.setattr(registry, "_REGISTRY", {**registry._REGISTRY, "synthetic_tasks": MultiTaskBuilder})
    args = [*QUICK[name], *(["--out", str(tmp_path / "out")] if name == "tuning" else [])]
    monkeypatch.setattr(sys, "argv", [str(EXAMPLES / f"{name}.py"), *args])
    runpy.run_path(str(EXAMPLES / f"{name}.py"), run_name="__main__")
    assert capsys.readouterr().out.strip()  # it printed its results
