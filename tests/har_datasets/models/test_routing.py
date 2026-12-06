from __future__ import annotations

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from har_datasets.models import LinearChainCRF, TwoStageClassifier, subject_search
from har_datasets.models.routing import (
    align_proba,
    check_searchable,
    fit_params,
    predict_params,
    predictions,
    predictor,
    routed_fit,
    subject_mixing,
    takes_groups,
    takes_sequences,
    warn_subject_mixing,
)

G, S = np.array(["a", "b"]), np.array([[0, 0.0], [0, 1.0]])


def test_plain_estimators_get_what_their_fit_takes():
    assert fit_params(LogisticRegression(), groups=G, sequences=S) == {}
    assert fit_params(LinearChainCRF(), groups=G, sequences=S) == {"sequences": S}
    two = fit_params(TwoStageClassifier(LogisticRegression()), groups=G, sequences=S)
    assert two == {"groups": G, "sequences": S}
    assert fit_params(TwoStageClassifier(LogisticRegression())) == {}  # nothing to pass
    assert not takes_groups(LogisticRegression()) and takes_groups(TwoStageClassifier(LogisticRegression()))


def test_pipelines_route_to_their_steps():
    pipe = make_pipeline(StandardScaler(), TwoStageClassifier(LogisticRegression()))
    assert fit_params(pipe, groups=G, sequences=S) == {"twostageclassifier__groups": G,
                                                         "twostageclassifier__sequences": S}  # fmt: skip
    assert takes_groups(pipe) and takes_sequences(pipe)
    # sequences go to the last step only: a sequence model earlier in a pipeline predicts no labels
    assert not takes_sequences(make_pipeline(LinearChainCRF(), StandardScaler()))
    assert fit_params(make_pipeline(StandardScaler(), LogisticRegression()), groups=G, sequences=S) == {}


def test_searches_get_groups_for_their_splitter_and_pass_the_rest_on():
    search = subject_search(make_pipeline(StandardScaler(), LogisticRegression()), {"logisticregression__C": [1]})
    assert fit_params(search, groups=G, sequences=S) == {"groups": G}
    nested = make_pipeline(StandardScaler(), search)
    assert fit_params(nested, groups=G) == {"gridsearchcv__groups": G}
    inner = GridSearchCV(TwoStageClassifier(LogisticRegression()), {"floor": [1e-4]}, cv=GroupKFold(2))
    assert fit_params(inner, groups=G, sequences=S) == {"groups": G, "sequences": S}
    assert takes_sequences(inner) and predict_params(inner, S) == {"sequences": S}
    assert predict_params(LogisticRegression(), S) == {}
    assert predictor(search) is search  # not fitted: no best estimator yet


def test_fitted_search_predicts_with_its_best_estimator():
    X = np.random.default_rng(0).normal(size=(40, 2))
    y = np.array(["a", "b"] * 20)
    search = subject_search(LogisticRegression(), {"C": [0.1, 1.0]}, n_splits=2).fit(X, y, groups=np.arange(40) % 4)
    assert predictor(search) is search.best_estimator_


def test_inner_cross_validation_that_mixes_subjects_is_found():
    assert subject_mixing(GridSearchCV(LogisticRegression(), {"C": [1]}, cv=3)) == ["GridSearchCV (cv=3)"]
    assert subject_mixing(GridSearchCV(LogisticRegression(), {"C": [1]}, cv=GroupKFold(2))) == []
    assert subject_mixing(subject_search(LogisticRegression(), {"C": [1]})) == []
    deep = make_pipeline(StandardScaler(), CalibratedClassifierCV(LogisticRegression(), cv=KFold(3)))
    assert [s.split(" ")[0] for s in subject_mixing(deep)] == ["calibratedclassifiercv"]
    assert subject_mixing(GridSearchCV(LogisticRegression(), {"C": [1]}, cv=[(np.arange(2), np.arange(2))])) == []
    with pytest.warns(UserWarning, match="ignores subjects"):
        warn_subject_mixing(deep)


def test_searches_over_sequence_models_are_refused():
    crf = LinearChainCRF()
    check_searchable(crf)  # not tuned: fine
    with pytest.raises(ValueError, match="not supported yet"):
        check_searchable(crf, tuned=True)
    with pytest.raises(ValueError, match="not supported yet"):
        check_searchable(GridSearchCV(crf, {"C": [1.0]}))
    with pytest.raises(ValueError, match=r"not supported yet"):
        check_searchable(make_pipeline(StandardScaler(), GridSearchCV(crf, {"C": [1.0]})))
    check_searchable(TwoStageClassifier(subject_search(LogisticRegression(), {"C": [1.0]})))  # stage 1 is tuned


def test_routed_fit_passes_what_each_step_takes():
    X, y = np.arange(8.0).reshape(4, 2), np.array(["a", "b", "a", "b"])
    groups, seq = np.array(["s0", "s1", "s2", "s3"]), np.column_stack([np.zeros(4), np.arange(4.0)])
    model = routed_fit(make_pipeline(StandardScaler(), LogisticRegression()), X, y, groups=groups, sequences=seq)
    assert model.predict(X).shape == (4,)
    crf = routed_fit(LinearChainCRF(max_iter=2), X, y, groups=groups, sequences=seq)  # sequences only
    assert crf.n_iter_ >= 1


class _Counting(LogisticRegression):
    """Counts the rows reaching predict / predict_proba / transform."""

    calls: list[str] = []  # noqa: RUF012 - reset per test

    def predict(self, X):
        _Counting.calls.append("predict")
        return super().predict(X)

    def predict_proba(self, X):
        _Counting.calls.append("predict_proba")
        return super().predict_proba(X)


class _CountingScaler(StandardScaler):
    def transform(self, X, copy=None):
        _Counting.calls.append("transform")
        return super().transform(X, copy=copy)


def test_predictions_transform_a_pipeline_once_and_keep_predict_labels(monkeypatch):
    monkeypatch.setattr(_Counting, "calls", [])
    X, y = np.random.default_rng(0).normal(size=(30, 3)), np.repeat(["a", "b", "c"], 10)
    pipe = make_pipeline(_CountingScaler(), _Counting()).fit(X, y)
    _Counting.calls.clear()
    out = predictions(pipe, X)
    assert _Counting.calls == ["transform", "predict", "predict_proba"]  # not once per method
    assert (out.labels == pipe.predict(X)).all() and np.array_equal(out.proba, pipe.predict_proba(X))
    assert out.classes.tolist() == ["a", "b", "c"]
    search = GridSearchCV(pipe, {"_counting__C": [0.1, 1.0]}, cv=KFold(2)).fit(X, y)
    assert (predictions(search, X).labels == search.predict(X)).all()  # through the best estimator


def test_predictions_without_probabilities():
    from sklearn.svm import LinearSVC

    X, y = np.random.default_rng(0).normal(size=(20, 2)), np.repeat(["a", "b"], 10)
    out = predictions(LinearSVC().fit(X, y), X)
    assert out.proba is None and out.labels.shape == (20,)


def test_predictions_of_sequence_models_use_one_pass(monkeypatch):
    X, y = np.random.default_rng(0).normal(size=(20, 2)), np.repeat(["a", "b"], 10)
    seq = np.column_stack([np.zeros(20), np.arange(20.0)])
    crf = LinearChainCRF(max_iter=3).fit(X, y, sequences=seq)
    monkeypatch.setattr(LinearChainCRF, "predict", lambda *a, **k: pytest.fail("predict_with_proba is enough"))
    out = predictions(crf, X, sequences=seq)
    assert np.array_equal(out.proba, crf.predict_proba(X, sequences=seq))


def test_align_proba():
    P = np.array([[0.3, 0.7]])
    np.testing.assert_array_equal(align_proba(P, ["b", "a"], ["a", "b", "c"]), [[0.7, 0.3, 0.0]])
    with pytest.raises(KeyError):
        align_proba(P, ["a", "z"], ["a", "b"])
