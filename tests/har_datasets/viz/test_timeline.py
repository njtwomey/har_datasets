from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

import har_datasets as hd  # noqa: E402
from har_datasets import viz  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _legend_colours(ax):
    return {h.get_label(): to_hex(h.get_facecolor()) for h in ax.get_legend().legend_handles}


@pytest.fixture
def without_first(windows):
    """An evaluation of windows that lack the dataset's first class, so the classes it saw are shifted."""
    sub = windows[windows.y != windows.classes[0]]
    return hd.fit_evaluate(sub, RandomForestClassifier(n_estimators=5, random_state=0), features="statistical",
                           strategy="kfold-2")  # fmt: skip


def test_timeline_colours_match_the_label_strip(dataset, without_first):
    strip = _legend_colours(viz.plot_labels(dataset, 0))
    timeline = _legend_colours(viz.plot_timeline(without_first, subject="0", session=0, classes=dataset.classes))
    assert set(dataset.classes[1:]) <= timeline.keys()
    assert {c: strip[c] for c in timeline} == timeline


def test_timeline_colours_default_to_the_windows_classes(dataset, without_first):
    assert without_first.report.all_classes == list(dataset.classes)
    strip = _legend_colours(viz.plot_labels(dataset, 0))
    timeline = _legend_colours(viz.plot_timeline(without_first, subject="0", session=0))
    assert {c: strip[c] for c in timeline} == timeline


def _flickering(n=10_800, step=1.28, seed=0):
    """Two methods' predictions of one long recording, flickering between six classes, as evaluations would hold."""
    rng = np.random.default_rng(seed)
    classes = [f"class {i}" for i in range(6)]
    true = np.repeat(rng.choice(classes, n // 60), 60)
    results = {}
    for name, p in [("forest", 0.3), ("logistic", 0.2)]:
        pred = np.where(rng.random(n) < p, rng.choice(classes, n), true)
        frame = pd.DataFrame({"subject": "1", "session": 0, "start": np.arange(n) * step, "y_true": true,
                              "y_pred": pred})  # fmt: skip
        results[name] = SimpleNamespace(predictions=frame)
    return results, classes


def _row_runs(labels):
    """(label, first, last + 1) of every run, by a plain loop."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((labels[start], start, i))
            start = i
    return out


def test_timeline_of_10k_windows_draws_one_artist_per_class_and_row():
    results, classes = _flickering()
    start = time.perf_counter()
    ax = viz.plot_timeline(results, classes=classes)
    ax.figure.canvas.draw()
    elapsed = time.perf_counter() - start
    assert len(ax.collections) == 3 * len(classes)  # true, forest, logistic: one collection per class each
    assert elapsed < 5, f"{elapsed:.1f} s"  # about 0.3 s; one artist per run (about 8,000) took 8 s
    colours = {c: s.colour for c, s in viz.class_styles(classes).items()}
    frame = results["forest"].predictions
    for row, column in enumerate(["y_true", "y_pred"]):
        labels = frame[column].to_numpy()
        expected = {c: [(a * 1.28 / 60, b * 1.28 / 60) for lab, a, b in _row_runs(labels) if lab == c] for c in classes}
        drawn = {}
        for collection in ax.collections[row * len(classes) : (row + 1) * len(classes)]:
            paths = collection.get_paths()
            (colour,) = {to_hex(c) for c in collection.get_facecolor()}
            label = next(c for c, v in colours.items() if v == colour)
            drawn[label] = sorted((float(p.vertices[:, 0].min()), float(p.vertices[:, 0].max())) for p in paths)
            ys = {float(v) for p in paths for v in p.vertices[:, 1]}
            assert sorted(ys) == pytest.approx([row - 0.38, row + 0.38])
        assert drawn.keys() == expected.keys()
        for c in classes:
            np.testing.assert_allclose(drawn[c], expected[c])
