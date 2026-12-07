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
    s = dataset.sessions[0]
    for ax, sensor in zip(fig.axes[:-1], ["wrist_right.acc", "wrist_right.gyro", "chest.acc"], strict=True):
        for line, axis in zip(ax.lines, "xyz", strict=True):  # every sample of the first 60 s, in its unit
            np.testing.assert_array_equal(
                line.get_ydata(), s.data[:3000, dataset.channel_names.index(f"{sensor}.{axis}")]
            )
        np.testing.assert_allclose(ax.lines[0].get_xdata(), np.arange(3000) / dataset.fs)
    assert fig.axes[0].get_ylabel() == dataset.channels[0].unit
    ax = viz.plot_class_durations(dataset)
    assert len(ax.patches) == len(dataset.classes) + 1  # + unlabelled
    durations = dataset.class_durations() / 60
    assert {t.get_text() for t in ax.get_yticklabels()} == {str(k) for k in durations.index}
    widths = {t.get_text(): p.get_width() for t, p in zip(ax.get_yticklabels(), ax.patches, strict=True)}
    assert widths == pytest.approx({str(k): v for k, v in durations.items()})
    assert widths["<unlabelled>"] == min(widths.values())  # sorted: shortest (the 20 s of label 0) at the bottom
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
    pooled = a.report.pooled
    ax = viz.plot_confusion(a)
    np.testing.assert_allclose(ax.images[0].get_array(), pooled.confusion.frame("true").to_numpy())
    assert [t.get_text() for t in ax.get_xticklabels()] == pooled.confusion.labels
    counts = viz.plot_confusion(pooled, normalize=None)
    np.testing.assert_array_equal(counts.images[0].get_array(), np.array(pooled.confusion.counts))
    fig = viz.plot_reliability(a)
    bins = [b for b in pooled.calibration.bins if b.count >= 20 and b.accuracy is not None]
    np.testing.assert_allclose(fig.axes[0].lines[1].get_ydata(), [b.accuracy for b in bins])
    ax = viz.plot_per_class(a)
    f1 = {c: s["f1"].mean for c, s in a.report.per_class_across_folds.items()}
    bars = {t.get_text(): p.get_width() for t, p in zip(ax.get_yticklabels(), ax.patches, strict=True)}
    assert bars == pytest.approx(f1)
    assert list(bars) == sorted(f1, key=f1.get)  # best at the top
    recall = viz.plot_per_class(pooled, "recall")
    assert sorted(p.get_width() for p in recall.patches) == pytest.approx(
        sorted(m.recall for m in pooled.per_class.values())
    )
    ax = viz.plot_folds(a)
    np.testing.assert_allclose(
        ax.collections[0].get_offsets()[:, 0], [f.report.flat()["f1_macro"] for f in a.report.folds]
    )
    assert ax.lines[0].get_xdata()[0] == pytest.approx(np.mean([f.report.flat()["f1_macro"] for f in a.report.folds]))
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


def _separable(seed: int = 0) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Three classes; f0 separates them, f1 is a near-copy of f0, f2 separates less, f3 is noise, f4 is constant."""
    rng = np.random.default_rng(seed)
    y = np.repeat(["a", "b", "c"], 100)
    level = np.repeat([0.0, 1.0, 2.0], 100)
    f0 = level + 0.1 * rng.standard_normal(300)
    F = np.stack([f0, f0 * 3 + 0.001 * rng.standard_normal(300), level + rng.standard_normal(300),
                  rng.standard_normal(300), np.ones(300)], axis=1)  # fmt: skip
    return F, [f"stats__ch__f{i}" for i in range(5)], y


def test_separating_features_skip_near_copies_and_constants():
    F, names, y = _separable()
    best = viz.separating_features(F, names, y, top=3)
    assert list(best.index) == ["stats__ch__f0", "stats__ch__f2", "stats__ch__f3"]
    assert best.is_monotonic_decreasing
    assert list(viz.separating_features(F, names, y, top=2, max_corr=1.0).index) == ["stats__ch__f0", "stats__ch__f1"]
    assert viz.separating_features(F[:, [4]], names[4:], y).empty


def test_parallel_plot():
    F, names, y = _separable()
    ax = viz.plot_parallel(F, names, y, top=3, classes=["c", "b", "a", "z"], heading="three")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["f0\nch", "f2\nch", "f3\nch"]
    assert ax.get_title(loc="left") == "three"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["c (100)", "b (100)", "a (100)"]
    medians = [line for line in ax.get_lines() if line.get_linewidth() == 2]
    assert medians[0].get_ydata()[0] == pytest.approx(5 / 6, abs=0.02)  # class c: the top third of f0, median 5/6
    mixed = viz.plot_parallel(F, ["stats__ch__f0", "other__ch__f1", *names[2:]], y, features=["stats__ch__f0",
                              "other__ch__f1"], lines=0)  # fmt: skip
    assert mixed.get_xticklabels()[1].get_text() == "f1\nch\n(other)"
    pairs = viz.plot_parallel(F[:, :2], ["correlation__corr__a__b", "correlation__corr__a__c"], y, lines=0)
    assert pairs.get_xticklabels()[0].get_text() == "corr\na\nb"
    with pytest.raises(ValueError, match="No feature"):
        viz.plot_parallel(F[:, [4]], names[4:], y)
    plt.close("all")
