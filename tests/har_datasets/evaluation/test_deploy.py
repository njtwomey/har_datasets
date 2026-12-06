from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import har_datasets as hd
from har_datasets.evaluation.deploy import Fitted, check_layout
from har_datasets.features import StatisticalFeatures
from har_datasets.features.compute import compute_features


class _MustNotFit(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise AssertionError("fitted before the windows were checked")


def test_transfer(windows, dataset):
    train, test = windows[windows.subjects != "3"], windows[windows.subjects == "3"]
    ev = hd.fit_evaluate_transfer(train, test, RandomForestClassifier(n_estimators=10, random_state=0),
                                  features="statistical")  # fmt: skip
    fold = ev.report.folds[0]
    assert ev.report.strategy == "transfer" and fold.train_dataset == fold.test_dataset == windows.dataset
    assert fold.train_subjects == ["0", "1", "2"] and fold.test_subjects == ["3"]
    assert (fold.n_train, fold.n_test) == (len(train), len(test))
    assert ev.report.pooled.overall.accuracy > 0.8
    assert ev.report.across_folds["accuracy"].std is None and "±" not in repr(ev)  # one fold: no spread
    with pytest.raises(ValueError, match="Incompatible windows"):  # checked before anything is fitted
        hd.fit_evaluate_transfer(windows, dataset.select(sites=["chest"]).window(2.0, 1.0), _MustNotFit(),
                                 features="statistical")  # fmt: skip


def test_fit_predicts_and_evaluates_new_windows(windows, dataset):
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


def test_fit_needs_features_it_can_compute_for_new_windows(windows):
    F, _ = compute_features(windows, "statistical")
    with pytest.raises(TypeError, match="precomputed matrix"):
        hd.fit(windows, DummyClassifier(), features=F)
    with pytest.raises(TypeError, match="per-scale mapping"):
        hd.fit(windows, DummyClassifier(), features={"2s": "statistical"})
    fitted = hd.fit(windows, DummyClassifier(), features=make_pipeline(StatisticalFeatures(), StandardScaler()))
    assert len(fitted.predict(windows)) == len(windows)


def test_check_layout_names_what_differs(windows, dataset):
    check_layout(windows.channel_names, windows.n_timesteps, windows, "the model expects")
    chest = dataset.select(sites=["chest"]).window(2.0, 1.0)
    with pytest.raises(ValueError, match=r"the model expects channels .* got .*harmonise"):
        check_layout(windows.channel_names, windows.n_timesteps, chest, "the model expects")
    with pytest.raises(ValueError, match="with 50 samples"):
        check_layout(windows.channel_names, 50, windows, "the model expects")


def test_evaluate_computes_features_once(windows, monkeypatch):
    """``Fitted.evaluate`` computes the windows' features once (for labels and probabilities) and reports once."""
    fitted = hd.fit(windows, RandomForestClassifier(n_estimators=5, random_state=0), features="statistical")
    assert isinstance(fitted, Fitted)
    calls = []
    features = fitted.estimator.steps[0][1]
    original = features.transform
    monkeypatch.setattr(features, "transform", lambda X: (calls.append(len(X)), original(X))[1])
    ev = fitted.evaluate(windows)
    assert calls == [len(windows)]
    assert ev.report.pooled == ev.report.folds[0].report  # one fold: pooled is that fold
