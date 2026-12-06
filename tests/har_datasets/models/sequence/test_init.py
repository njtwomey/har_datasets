from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import issparse
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

import har_datasets as hd
from har_datasets.features import StatisticalFeatures
from har_datasets.models.routing import predictions
from har_datasets.models.sequence import LinearChainCRF, TwoStageClassifier

MODELS = [
    LinearChainCRF(max_iter=20),
    TwoStageClassifier(LogisticRegression(), max_iter=20),
    TwoStageClassifier(LogisticRegression(), second="hmm"),
    TwoStageClassifier(LogisticRegression(), decode="marginal", max_iter=20),
]


def _fit(model, X, y, seq, groups):
    kw = {"groups": groups} if isinstance(model, TwoStageClassifier) else {}
    return clone(model).fit(X, y, sequences=seq, **kw)


def test_the_package_exports_both_models():
    import har_datasets.models as models
    import har_datasets.models.sequence as sequence

    assert sequence.__all__ == ["LinearChainCRF", "TwoStageClassifier"]
    assert models.LinearChainCRF is LinearChainCRF and models.TwoStageClassifier is TwoStageClassifier


@pytest.mark.parametrize("model", MODELS, ids=lambda m: repr(m)[:40])
def test_predict_with_proba_is_predict_and_predict_proba(chains_data, model):
    X, y, seq, groups = chains_data(5, n_rec=4, length=40)
    fitted = _fit(model, X, y, seq, groups)
    Xt, _, seqt, _ = chains_data(6, n_rec=3, length=30)
    labels, proba = fitted.predict_with_proba(Xt, sequences=seqt)
    assert (labels == fitted.predict(Xt, sequences=seqt)).all()
    np.testing.assert_array_equal(proba, fitted.predict_proba(Xt, sequences=seqt))
    routed = predictions(fitted, Xt, sequences=seqt)  # what fit_evaluate uses: the same, from one call
    assert (routed.labels == labels).all() and np.array_equal(routed.proba, proba)


@pytest.mark.parametrize("model", MODELS[:2], ids=["crf", "two_stage"])
def test_chains_follow_sequences_not_row_order(chains_data, model):
    X, y, seq, groups = chains_data(5, n_rec=4, length=40)
    model = _fit(model, X, y, seq, groups)
    Xt, _, seqt, _ = chains_data(6, n_rec=3, length=30)
    expected = model.predict_proba(Xt, sequences=seqt)
    order = np.random.default_rng(0).permutation(len(Xt))  # shuffled rows: the same chains
    np.testing.assert_allclose(model.predict_proba(Xt[order], sequences=seqt[order]), expected[order], atol=1e-10)
    assert (model.predict(Xt[order], sequences=seqt[order]) == model.predict(Xt, sequences=seqt)[order]).all()
    # a long gap in a recording breaks its chain: the same as two recordings
    gap, split = seqt.copy(), seqt.copy()
    second = np.flatnonzero((seqt[:, 0] == 0) & (seqt[:, 1] >= 15))
    gap[second, 1] += 1000.0
    split[second, 0] = 99
    np.testing.assert_allclose(model.predict_proba(Xt, sequences=gap), model.predict_proba(Xt, sequences=split))
    # duplicated windows (the same recording and start) stay in the chain, side by side
    dup = np.concatenate([np.arange(len(Xt)), [0, 1]])
    P = model.predict_proba(Xt[dup], sequences=seqt[dup])
    assert P.shape == (len(dup), 3) and np.isfinite(P).all()
    np.testing.assert_allclose(P.sum(1), 1)


def test_sklearn_conventions(chains_data):
    X, y, seq, groups = chains_data(1, n_rec=4, length=30)
    for model in [LinearChainCRF(max_iter=5), TwoStageClassifier(LogisticRegression(), max_iter=5)]:
        with pytest.raises(NotFittedError):
            model.predict(X, sequences=seq)
        codes = np.unique(y, return_inverse=True)[1] + 10  # integer labels stay integers
        fitted = _fit(model, X, codes, seq, groups)
        assert fitted.classes_.dtype.kind == "i" and fitted.classes_.tolist() == [10, 11, 12]
        assert fitted.predict(X, sequences=seq).dtype.kind == "i"
        assert fitted.n_features_in_ == 2 and fitted.n_iter_ >= 1
        with pytest.raises(ValueError, match="features"):
            fitted.predict(X[:, :1], sequences=seq)
        with pytest.raises(ValueError, match="Unknown label type"):
            _fit(model, X, np.linspace(0, 1, len(y)), seq, groups)


def test_fit_evaluate_with_per_fold_features_and_sequence_models(windows):
    model = TwoStageClassifier(LogisticRegression(max_iter=500), inner_splits=2, max_iter=20)
    ev = hd.fit_evaluate(windows, model, features=make_pipeline(StatisticalFeatures(), StandardScaler()),
                         strategy="kfold-2")  # fmt: skip
    assert ev.report.pooled.segments is not None and ev.report.pooled.overall.accuracy > 0.8
    with pytest.raises(ValueError, match="not supported yet"):
        hd.fit_evaluate(windows, LinearChainCRF(), features="statistical", grid_search={"C": [1.0]})


# scikit-learn's estimator checks call fit / predict without sequences: these test-only versions supply them


def _one_chain(X):
    n = X.shape[0] if issparse(X) else len(np.asarray(X))
    return np.column_stack([np.zeros(n), np.arange(n, dtype=float)])


def _three_chains(X):
    n = X.shape[0] if issparse(X) else len(np.asarray(X))
    return np.column_stack([np.arange(n) % 3, np.arange(n, dtype=float)])


class _CheckedCRF(LinearChainCRF):
    def fit(self, X, y, sequences=None):
        return super().fit(X, y, sequences=_one_chain(X) if sequences is None else sequences)

    def predict(self, X, sequences=None):
        return super().predict(X, sequences=_one_chain(X) if sequences is None else sequences)

    def predict_proba(self, X, sequences=None):
        return super().predict_proba(X, sequences=_one_chain(X) if sequences is None else sequences)


class _CheckedTwoStage(TwoStageClassifier):
    def fit(self, X, y, groups=None, sequences=None):
        return super().fit(X, y, groups=groups, sequences=_three_chains(X) if sequences is None else sequences)

    def predict(self, X, sequences=None):
        return super().predict(X, sequences=_three_chains(X) if sequences is None else sequences)

    def predict_proba(self, X, sequences=None):
        return super().predict_proba(X, sequences=_three_chains(X) if sequences is None else sequences)


def _deliberate(estimator):
    """The checks sequence models fail by design."""
    out = {
        "check_methods_sample_order_invariance": "a window's label depends on its neighbours in time",
        "check_methods_subset_invariance": "a subset of a chain is another chain, with other neighbours",
    }
    if getattr(estimator, "second", None) == "hmm":
        out["check_classifiers_train"] = "Viterbi: predict is the most likely sequence, not argmax of predict_proba"
        out["check_non_transformer_estimators_n_iter"] = "the HMM only counts (n_iter_ = 0); max_iter is the CRF's"
    return out


@parametrize_with_checks(
    [
        _CheckedCRF(max_iter=5),
        _CheckedTwoStage(LogisticRegression(), max_iter=5),
        _CheckedTwoStage(LogisticRegression(), second="hmm"),
    ],
    expected_failed_checks=_deliberate,
)
def test_sklearn_estimator_checks(estimator, check):
    check(estimator)
