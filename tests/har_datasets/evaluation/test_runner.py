from __future__ import annotations

import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

import har_datasets as hd
from har_datasets.evaluation import Evaluation, EvaluationReport


def test_report_is_complete_and_round_trips(windows, tmp_path):
    ev = hd.fit_evaluate(windows, RandomForestClassifier(n_estimators=10, random_state=0), features="statistical",
                     strategy="kfold-2")  # fmt: skip
    rep = ev.report
    assert rep.strategy == "kfold-2" and len(rep.folds) == 2
    all_subjects = set(windows.subjects.tolist())
    for f in rep.folds:
        assert set(f.train_subjects).isdisjoint(f.test_subjects)
        assert set(f.train_subjects) | set(f.test_subjects) == all_subjects
        assert f.report.confusion.labels == rep.classes
        assert sum(map(sum, f.report.confusion.counts)) == f.n_test
    assert rep.pooled.overall.n_samples == len(windows)
    assert rep.pooled.calibration is not None and rep.pooled.overall.auroc is not None
    assert rep.across_folds["f1_macro"].n == 2
    assert set(rep.per_class_across_folds) == set(rep.classes)
    assert {f"proba__{c}" for c in rep.classes} <= set(ev.predictions.columns)
    assert ev.probabilities is not None and np.allclose(ev.probabilities.sum(axis=1), 1)

    ev.save(tmp_path / "run")
    json.loads((tmp_path / "run" / "results.json").read_text())
    back = Evaluation.load(tmp_path / "run")
    assert back.report == rep
    assert EvaluationReport.load(tmp_path / "run" / "results.json").pooled == rep.pooled
    assert back.summary().loc["accuracy", "pooled"] == ev.summary().loc["accuracy", "pooled"]


def test_without_probabilities(windows):
    ev = hd.fit_evaluate(windows, LinearSVC(), features="statistical", strategy="kfold-2")
    assert ev.probabilities is None
    assert ev.report.pooled.overall.log_loss is None and ev.report.pooled.calibration is None
    assert ev.report.across_folds["log_loss"].n == 0


def test_transfer(windows):
    ev = hd.fit_evaluate_transfer(windows, windows, RandomForestClassifier(n_estimators=5), features="statistical")
    assert ev.report.strategy == "transfer" and ev.report.folds[0].train_dataset == windows.dataset


def test_multiscale_windows_with_per_scale_features(dataset):
    from har_datasets.transforms import make_multiscale_windows

    w = make_multiscale_windows(dataset, 1.0, [1, 4])
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    ev = hd.fit_evaluate(w, model, features={"1s": "statistical", "4s": "spectral"}, strategy="kfold-2")
    assert ev.report.pooled.overall.n_samples == len(w)
    assert ev.report.pooled.overall.accuracy > 0.5


def test_fixed_folds_and_cached_models(dataset, tmp_path):
    from har_datasets.core.cache import Cache
    from har_datasets.evaluation import Folds
    from har_datasets.flows import Flow, Resample, Window

    windows = Flow(steps=[Resample(fs=25)], window=Window(size=2, step=1))(dataset.with_fingerprint("src"))
    folds = Folds.make(dataset, "kfold-2")
    cache = Cache(tmp_path / "cache", models=True)
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    first = hd.fit_evaluate(windows, model, features="statistical", strategy=folds, cache=cache)
    assert first.fold_subjects == folds
    assert all(f.model_key for f in first.report.folds)
    hits = cache.hits
    again = hd.fit_evaluate(windows, model, features="statistical", strategy=first.fold_subjects, cache=cache)
    assert cache.hits >= hits + 2  # both folds' models loaded, not refitted
    assert again.predictions["y_pred"].tolist() == first.predictions["y_pred"].tolist()
    other = hd.fit_evaluate(windows, RandomForestClassifier(n_estimators=5), features="statistical",
                            strategy=folds, cache=cache)  # fmt: skip
    assert {f.model_key for f in other.report.folds}.isdisjoint({f.model_key for f in first.report.folds})
    reloaded = first.model(0, cache)
    test = first.predictions["fold"] == 0
    F, _ = hd.features.compute_features(windows, "statistical")
    idx = first.predictions.loc[test, "index"].to_numpy()
    assert reloaded.predict(F[idx]).tolist() == first.predictions.loc[test, "y_pred"].tolist()


def test_fit_predicts_and_evaluates_new_windows(windows, dataset):
    import pytest

    fitted = hd.fit(windows, RandomForestClassifier(n_estimators=5, random_state=0), features="statistical")
    assert fitted.classes == tuple(sorted(set(windows.y.tolist()))) and fitted.n_train == len(windows)
    frame = fitted.predict(windows)
    assert len(frame) == len(windows)
    assert {"subject", "session", "start", "y_true", "y_pred"} <= set(frame.columns)
    proba = frame[[f"proba__{c}" for c in fitted.classes]].to_numpy()
    assert np.allclose(proba.sum(axis=1), 1)
    ev = fitted.evaluate(windows)
    assert ev.report.strategy == "transfer" and ev.report.folds[0].n_train == len(windows)
    assert (ev.predictions["y_pred"].to_numpy() == frame["y_pred"].to_numpy()).all()
    with pytest.raises(ValueError, match="Incompatible windows"):
        fitted.predict(dataset.select(sites=["chest"]).window(2.0, 1.0))


def test_fitted_models_remember_their_task(multitask):
    w = multitask.window(2.0, 1.0, keep_unlabelled=True)
    rooms = w.task("location")
    fitted = hd.fit(rooms, RandomForestClassifier(n_estimators=5, random_state=0), features="statistical")
    assert fitted.task == "location" and fitted.classes == ("hall", "kitchen", "lounge")
    assert "task='location'" in repr(fitted)
    ev = fitted.evaluate(w)  # scored on the room, although the windows' target is the activity
    assert ev.report.classes == ["hall", "kitchen", "lounge"] and ev.report.provenance.task == "location"
    assert ev.report.folds[0].n_test == len(rooms)
    pred = fitted.predict(w)  # every window; y_true is the room ("" where there is none)
    assert len(pred) == len(w)
    np.testing.assert_array_equal(pred["y_true"], w.tasks["location"].y)
    plain = hd.fit_evaluate(w.labelled(), LinearSVC(), features="statistical", strategy="kfold-2")
    assert plain.report.provenance.task == "activity"
