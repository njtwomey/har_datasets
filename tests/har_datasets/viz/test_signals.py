from __future__ import annotations

import itertools
import time
import warnings
from dataclasses import replace

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

from har_datasets import viz  # noqa: E402
from har_datasets.viz.signals import envelope  # noqa: E402
from har_datasets.viz.style import MUTED  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_label_strip_on_its_own_keeps_its_axis_and_legend(dataset):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # e.g. "constrained_layout not applied because axes sizes collapsed"
        ax = viz.plot_labels(dataset, 0)
        fig = ax.figure
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend = ax.get_legend()
    assert [t.get_text() for t in legend.get_texts()] == [*dataset.classes, "unlabelled"]
    assert ax.get_xlabel() == "time (s)"
    box, page = legend.get_window_extent(renderer), fig.bbox
    assert box.y0 >= page.y0 and box.y1 <= page.y1  # the legend is inside the figure
    assert box.y1 <= ax.get_window_extent(renderer).y0  # and below the strip
    assert ax.get_window_extent(renderer).height > 10  # the strip itself did not collapse


def test_label_strip_without_legend(dataset):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ax = viz.plot_labels(dataset, 0, legend=False)
        ax.figure.canvas.draw()
    assert ax.get_legend() is None


def _runs(labels):
    """(label, start, end) of every run of equal labels: the plain loop the strip must agree with."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((int(labels[start]), start, i))
            start = i
    return out


def _spans(collection):
    return sorted((float(p.vertices[:, 0].min()), float(p.vertices[:, 0].max())) for p in collection.get_paths())


def test_label_strip_draws_each_run_in_its_class_colour(dataset):
    ax = viz.plot_labels(dataset, 0)
    labels = dataset.sessions[0].labels
    runs = _runs(labels)
    codes = list(dict.fromkeys(code for code, _, _ in runs))  # in order of first appearance
    assert len(ax.collections) == len(codes)  # one artist per class, not one per run
    styles = viz.class_styles(dataset.classes)
    for collection, code in zip(ax.collections, codes, strict=True):
        colour = MUTED if code < 0 else styles[dataset.classes[code]].colour
        assert to_hex(collection.get_facecolor()[0]) == colour
        expected = [(a / dataset.fs, b / dataset.fs) for c, a, b in runs if c == code]
        np.testing.assert_allclose(_spans(collection), expected)
    assert ax.get_xlim() == (0, len(labels) / dataset.fs)


def test_label_strip_of_a_span(dataset):
    ax = viz.plot_labels(dataset, 1, start=10, duration=30)
    spans = sorted(s for c in ax.collections for s in _spans(c))
    assert spans[0][0] == 10 and spans[-1][1] == 40
    assert all(a[1] == b[0] for a, b in itertools.pairwise(spans))  # the strip has no gaps


def _envelope_reference(y, points):
    """Stretch by stretch: the positions of its minimum and maximum, in time order."""
    if len(y) <= points:
        return list(range(len(y)))
    width = -(-len(y) // (points // 2))
    out = []
    for start in range(0, len(y), width):
        part = y[start : start + width]
        out += sorted([start + int(np.argmin(part)), start + int(np.argmax(part))])
    return out


@pytest.mark.parametrize(("n", "points"), [(10, 4000), (1001, 100), (12_345, 999), (100_000, 4000), (7, 2)])
def test_envelope_matches_the_plain_loop(n, points):
    y = np.random.default_rng(n).standard_normal(n)
    y[n // 3] = 50.0  # a spike
    keep = envelope(y, points)
    assert keep.tolist() == _envelope_reference(y, points)
    assert len(keep) <= max(points, n if n <= points else 0)
    assert y[keep].max() == 50.0 and y[keep].min() == y.min()  # every peak and trough survives
    assert envelope(y, None).tolist() == list(range(n))


def _long(dataset, hours=3.0):
    """The synthetic dataset's first session, repeated to last ``hours`` at 50 Hz, with flickering labels."""
    s = dataset.sessions[0]
    reps = int(hours * 3600 * dataset.fs) // len(s) + 1
    labels = np.tile(s.labels, reps)
    flicker = np.random.default_rng(0).random(len(labels)) < 1e-3
    labels[flicker] = (labels[flicker] + 1) % len(dataset.classes)
    return replace(dataset, sessions=(replace(s, data=np.tile(s.data, (reps, 1)), labels=labels),))


def test_long_session_is_drawn_quickly_and_keeps_its_peaks(dataset):
    long = _long(dataset)
    data = long.sessions[0].data
    start = time.perf_counter()
    fig = viz.plot_session(long, 0)
    fig.canvas.draw()
    elapsed = time.perf_counter() - start
    for ax in fig.axes[:-1]:
        for line in ax.lines:
            assert len(line.get_ydata()) <= viz.signals.POINTS
    first = fig.axes[0].lines[0].get_ydata()
    assert first.max() == data[:, 0].max() and first.min() == data[:, 0].min()
    assert len(fig.axes[-1].collections) <= len(long.classes) + 1  # one per class, however many runs
    assert elapsed < 10, f"{elapsed:.1f} s"  # about 0.5 s; drawing every sample and run took over 10 s
