from __future__ import annotations

from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.features import StatisticalFeatures
from har_datasets.models import subject_search


def _spy_groups(monkeypatch):
    seen = []
    original = GroupKFold.split

    def spy(self, X, y=None, groups=None):
        seen.append(groups)
        return original(self, X, y, groups)

    monkeypatch.setattr(GroupKFold, "split", spy)
    return seen


def test_grid_search_argument(windows, monkeypatch):
    seen = _spy_groups(monkeypatch)
    res = hd.fit_evaluate(
        windows,
        model=make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", random_state=0)),
        features="statistical",
        strategy="kfold-2",
        grid_search={"sgdclassifier__alpha": [1e-4, 1e-2]},
        inner_splits=2,
    )
    assert res.report.across_folds["accuracy"].mean > 0.9
    assert seen and all(g is not None for g in seen)  # inner CV received subject groups
    for fold in res.report.folds:
        assert fold.best_params is not None and fold.best_params["sgdclassifier__alpha"] in (1e-4, 1e-2)
        assert fold.best_inner_score is not None


def test_grid_search_with_per_fold_features(windows):
    """A transformer that is not stateless is fitted per fold; grid keys still name the model's own params."""
    res = hd.fit_evaluate(
        windows,
        model=RandomForestClassifier(n_estimators=10, random_state=0),
        features=make_pipeline(StatisticalFeatures(), StandardScaler()),
        strategy="kfold-2",
        grid_search={"max_depth": [2, None]},
        inner_splits=2,
    )
    assert all(set(f.best_params or {}) == {"model__max_depth"} for f in res.report.folds)


def test_explicit_subject_search(windows, monkeypatch):
    seen = _spy_groups(monkeypatch)
    search = subject_search(
        make_pipeline(StatisticalFeatures(), RandomForestClassifier(n_estimators=10, random_state=0)),
        {"randomforestclassifier__max_depth": [2, None]},
        n_splits=2,
    )
    res = hd.fit_evaluate(windows, search, strategy="kfold-2")
    assert res.summary().loc["accuracy", "mean"] > 0.9
    assert seen and all(g is not None for g in seen)


def test_warns_when_inner_cv_ignores_subjects(windows):
    messages = []
    sink = logger.add(messages.append, level="WARNING")
    logger.enable("har_datasets")
    try:
        search = GridSearchCV(
            make_pipeline(StatisticalFeatures(), RandomForestClassifier(n_estimators=5)),
            {"randomforestclassifier__max_depth": [2]},
            cv=2,
        )
        hd.fit_evaluate(windows, search, strategy="kfold-2")
    finally:
        logger.remove(sink)
        logger.disable("har_datasets")
    assert any("ignores subjects" in str(m) for m in messages)
