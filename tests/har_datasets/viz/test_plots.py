from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

import har_datasets as hd  # noqa: E402
from har_datasets import viz  # noqa: E402
from har_datasets.features.compute import compute_features  # noqa: E402
from har_datasets.transforms import make_multiscale_windows  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_dataset_plots(dataset):
    fig = viz.plot_session(dataset, 0, duration=60)
    assert len(fig.axes) == 4  # every channel: three sensors, then the activity timeline
    ax = viz.plot_class_durations(dataset)
    assert len(ax.patches) == len(dataset.classes) + 1  # + unlabelled
    with pytest.raises(KeyError):
        viz.plot_signals(dataset, channels=["nope"])


def _titles(fig):
    return [ax.get_title(loc="left") for ax in fig.axes[:-1]]


def test_session_subplots(dataset):
    by_sensor = viz.plot_session(dataset, 0, duration=60)
    assert _titles(by_sensor) == ["wrist_right.acc", "wrist_right.gyro", "chest.acc"]
    assert {ax.lines[0].get_label() for ax in by_sensor.axes[:-1]} == {"x"}
    assert len({ax.lines[0].get_color() for ax in by_sensor.axes[:-1]}) == 1  # x: one colour in every subplot

    by_modality = viz.plot_session(dataset, 0, subplots="modality", duration=60)
    assert _titles(by_modality) == ["acc", "gyro"]
    acc = by_modality.axes[0].lines
    assert [line.get_label() for line in acc][:4] == ["wrist_right.x", "wrist_right.y", "wrist_right.z", "chest.x"]
    assert len({line.get_color() for line in acc[:3]}) == 1  # colour marks the placement ...
    assert acc[0].get_color() != acc[3].get_color()
    assert [line.get_linestyle() for line in acc[:3]] == ["-", "--", ":"]  # ... line style the axis

    assert _titles(viz.plot_session(dataset, 0, subplots="placement", duration=60)) == ["wrist_right", "chest"]
    assert len(viz.plot_session(dataset, 0, subplots="channel", duration=60).axes) == len(dataset.channels) + 1
    assert len(viz.plot_session(dataset, 0, subplots=None, duration=60).axes) == 2
    chest = viz.plot_session(dataset, 0, channels=["chest.acc.x", "chest.acc.y"], subplots=None, duration=60)
    assert _titles(chest) == ["chest.acc"]  # what every line shares goes in the title
    with pytest.raises(ValueError, match="subplots"):
        viz.plot_session(dataset, 0, subplots="site")  # type: ignore[arg-type]


def test_window_and_feature_plots(dataset):
    w = make_multiscale_windows(dataset, 1.0, [1, 4])
    fig = viz.plot_window(w, 3)
    assert len(fig.axes) == 2
    F, names = compute_features(w.view("1s"), "statistical")
    viz.plot_feature_by_class(F, names, w.y, names[0])
    assert len(viz.plot_embedding(F, w.y).axes) == 1  # three classes: one panel
    many = np.array([f"c{i % 5}" for i in range(len(w))])
    assert len([a for a in viz.plot_embedding(F, many).axes if a.get_visible()]) == 5


def test_result_plots(windows):
    a = hd.fit_evaluate(windows, RandomForestClassifier(n_estimators=5, random_state=0), features="statistical",
                        strategy="kfold-2")  # fmt: skip
    b = hd.fit_evaluate(windows, RandomForestClassifier(n_estimators=20, random_state=0), features="statistical",
                        strategy=a.fold_subjects)  # fmt: skip
    viz.plot_confusion(a)
    viz.plot_confusion(a.report.pooled, normalize=None)
    viz.plot_reliability(a)
    viz.plot_per_class(a)
    viz.plot_per_class(a.report.pooled, "recall")
    viz.plot_folds(a)
    ax = viz.plot_subjects(a)
    assert len(ax.get_xticklabels()) == len(set(windows.subjects.tolist()))
    viz.plot_subjects({"small": a, "large": b}, "log_loss")
    viz.plot_comparison({"small": a, "large": b})
    viz.plot_class_delta(a, b, labels=("small", "large"))
    assert hd.viz is viz


def test_timeline_and_comparison_plots(windows):
    from sklearn.dummy import DummyClassifier

    folds = hd.Folds.make(windows, "loso")
    a = hd.fit_evaluate(windows, RandomForestClassifier(n_estimators=10, random_state=0), features="statistical",
                        strategy=folds)  # fmt: skip
    b = hd.fit_evaluate(windows, DummyClassifier(), features="statistical", strategy=folds)
    ax = viz.plot_timeline({"forest": a, "majority": b})
    assert [t.get_text() for t in ax.get_yticklabels()] == ["true", "forest", "majority"]
    viz.plot_timeline(a, subject="1", start=0, end=30)
    c = hd.compare({"forest": a, "majority": b, "again": a})
    viz.plot_paired(c)
    viz.plot_differences(c)
    ax = viz.plot_critical_difference(c)
    assert any("CD =" in t.get_text() for t in ax.texts)
