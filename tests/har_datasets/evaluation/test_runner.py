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
