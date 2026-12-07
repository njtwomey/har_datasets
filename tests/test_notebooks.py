"""Run every tutorial notebook end to end (opt-in, before a merge or release: ``make test-notebooks``).

The notebooks run in memory and are never written back, so their committed outputs stay as they are. They use the
real data home, as when they are run by hand: a dataset that is not prepared yet is downloaded, and flows, features,
models and results are cached there.

Each notebook has a time budget, in seconds, for a machine with the datasets prepared and the caches warm. A notebook
still running when its budget is spent fails. ``HAR_NOTEBOOK_BUDGET_SCALE`` multiplies every budget (e.g. 3 for a
cold cache or a slower machine).
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))

# About three times the measured run time with prepared datasets and warm caches, rounded up; more where a cold
# cache (after a change to flows or features) takes much longer, as for the pool in 09.
BUDGET = {
    "01_datasets": 120,
    "02_flows_and_filters": 120,
    "02a_channel_names": 120,
    "03_features": 120,
    "04_predictions": 300,
    "04a_ways_of_evaluating": 600,
    "05_multiscale": 300,
    "06_learned_features": 900,
    "07_sequence_models": 300,
    "08_comparing_methods": 3600,
    "09_pooled_data": 1800,
    "10_alignment": 1800,
    "11_custom_modalities": 600,
    "12_several_tasks": 900,
    "13_nonlinear_features": 1800,
    "14_feature_sets_side_by_side": 1800,
    "15_universal_background_model": 2700,
    "16_neural_networks": 1800,
}
DEFAULT_BUDGET = 600

opt_in = pytest.mark.skipif(
    os.environ.get("HAR_TEST_NOTEBOOKS") != "1",
    reason="set HAR_TEST_NOTEBOOKS=1 to run the notebooks (make test-notebooks)",
)


def budget(name: str) -> float:
    """Seconds allowed for notebook ``name``."""
    return BUDGET.get(name, DEFAULT_BUDGET) * float(os.environ.get("HAR_NOTEBOOK_BUDGET_SCALE", "1"))


def output_text(nb: dict) -> str:
    """Everything the notebook's code cells printed or displayed, as text."""
    return json.dumps([cell.get("outputs", []) for cell in nb["cells"] if cell["cell_type"] == "code"])


def test_every_notebook_has_a_budget():  # part of the normal suite: a new notebook needs a budget
    assert {p.stem for p in NOTEBOOKS} == set(BUDGET)


def build_script():
    spec = importlib.util.spec_from_file_location("build_notebooks", ROOT / "scripts" / "build_notebooks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_matches_its_source(path):  # part of the normal suite: edit notebooks/src, then make notebooks
    script = build_script()
    source = ROOT / "notebooks" / "src" / f"{path.stem}.py"
    assert source.exists(), f"{path.name} has no source {source.relative_to(ROOT)}"
    assert script.notebook_cells(path) == script.parse(source.read_text()), (
        f"{path.name} differs from notebooks/src/{path.stem}.py: rebuild it with make notebooks NB={path.stem}"
    )


@pytest.mark.notebooks
@opt_in
@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_runs(path, tmp_path):
    nbformat = pytest.importorskip("nbformat", reason="needs the notebooks group: uv run --group notebooks")
    nbclient = pytest.importorskip("nbclient", reason="needs the notebooks group: uv run --group notebooks")
    allowed = budget(path.stem)
    nb = nbformat.read(path, as_version=4)
    deadline = time.monotonic() + allowed
    client = nbclient.NotebookClient(
        nb,
        timeout_func=lambda _cell: max(1, int(deadline - time.monotonic())),  # what is left of the notebook's budget
        resources={"metadata": {"path": str(path.parent)}},  # run from notebooks/, as Jupyter does
    )
    started = time.monotonic()
    try:
        client.execute()
    except nbclient.exceptions.CellTimeoutError:
        pytest.fail(
            f"{path.name} ran past its budget of {allowed:.0f} s (HAR_NOTEBOOK_BUDGET_SCALE scales it)", pytrace=False
        )
    except nbclient.exceptions.CellExecutionError as error:
        nbformat.write(nb, tmp_path / path.name)
        pytest.fail(f"{path.name} failed (partly run copy: {tmp_path / path.name}):\n{error}", pytrace=False)
    print(f"{path.name}: {time.monotonic() - started:.0f} s of {allowed:.0f} s")  # shown with -s or -rP
    leaked = [p for p in (str(Path.home()), str(ROOT)) if p in output_text(nb)]
    assert not leaked, f"{path.name} shows local paths in its outputs: {leaked}"
