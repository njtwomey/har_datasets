from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

import har_datasets as hd


def test_fit_evaluate_tasks_evaluates_every_task_on_the_same_folds(multitask):
    w = multitask.window(2.0, 1.0, keep_unlabelled=True)
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    results = hd.fit_evaluate_tasks(w, model, features="statistical", strategy="kfold-2")
    assert list(results) == ["activity", "location"]
    activity, location = results["activity"], results["location"]
    assert location.report.classes == ["hall", "kitchen", "lounge"]
    assert set(activity.report.classes) == {"running", "sitting", "walking"}
    assert location.report.provenance.task == "location" and activity.report.provenance.task == "activity"
    assert location.report.pooled.overall.n_samples == len(w.task("location"))
    assert [f.test_subjects for f in location.report.folds] == [f.test_subjects for f in activity.report.folds]
    assert location.report.pooled.overall.accuracy > 0.5  # the room is learnable (from the activity's signal)
    only = hd.fit_evaluate_tasks(w, model, tasks=["location"], features="statistical", strategy="kfold-2")
    assert list(only) == ["location"]
    with pytest.raises(KeyError, match="No tasks"):
        hd.fit_evaluate_tasks(w, model, tasks=["room"])


def test_a_precomputed_matrix_is_cut_to_each_task(multitask):
    from har_datasets.features.compute import compute_features

    w = multitask.window(2.0, 1.0, keep_unlabelled=True)
    F, _ = compute_features(w, "statistical")
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    from_matrix = hd.fit_evaluate_tasks(w, model, features=F, strategy="kfold-2")
    from_preset = hd.fit_evaluate_tasks(w, model, features="statistical", strategy="kfold-2")
    for task in ["activity", "location"]:
        assert from_matrix[task].report.pooled.overall.n_samples == len(w.task(task))
        np.testing.assert_array_equal(from_matrix[task].predictions["y_pred"], from_preset[task].predictions["y_pred"])
    with pytest.raises(ValueError, match="rows"):
        hd.fit_evaluate_tasks(w, model, features=F[1:], strategy="kfold-2")
