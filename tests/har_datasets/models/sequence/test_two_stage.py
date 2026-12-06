from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import har_datasets as hd
from har_datasets.flows import Flow, Window
from har_datasets.models import subject_search
from har_datasets.models.sequence import TwoStageClassifier


@pytest.mark.parametrize(
    "kw", [{}, {"unary": "linear"}, {"use_features": True}, {"second": "hmm"}, {"decode": "marginal"}]
)
def test_beats_stage_one(chains_data, kw):
    X, y, seq, groups = chains_data(1)
    Xt, yt, seqt, _ = chains_data(2)
    base = LogisticRegression()
    window_acc = (clone(base).fit(X, y).predict(Xt) == yt).mean()
    model = TwoStageClassifier(base, **kw).fit(X, y, groups=groups, sequences=seq)
    assert (model.predict(Xt, sequences=seqt) == yt).mean() > window_acc + 0.15
    np.testing.assert_allclose(model.predict_proba(Xt, sequences=seqt).sum(1), 1)
    assert model.transitions_.shape == (3, 3)
    if not kw:
        assert model.temperature_ is not None and model.temperature_ > 0


def test_marginal_decoding_is_argmax_of_the_probabilities(chains_data):
    X, y, seq, groups = chains_data(1, n_rec=6, length=50)
    model = TwoStageClassifier(LogisticRegression(), decode="marginal", max_iter=20)
    model.fit(X, y, groups=groups, sequences=seq)
    proba = model.predict_proba(X, sequences=seq)
    assert (model.predict(X, sequences=seq) == model.classes_[proba.argmax(1)]).all()


def test_stage_one_classes_it_never_saw_get_zero(chains_data):
    """An inner fold without a class: stage 1's probabilities are aligned to every class, the missing one at zero."""
    X, y, seq, groups = chains_data(1, n_rec=6, length=50)
    model = TwoStageClassifier(LogisticRegression(), max_iter=5).fit(X, y, groups=groups, sequences=seq)
    stage1 = LogisticRegression().fit(X[y != "b"], y[y != "b"])
    P = model._proba(stage1, X)
    assert P.shape == (len(X), 3) and not P[:, 1].any()
    np.testing.assert_allclose(P[:, [0, 2]], stage1.predict_proba(X))


def test_needs_sequences_and_probabilities(chains_data):
    X, y, seq, groups = chains_data(1, n_rec=4, length=30)
    with pytest.raises(ValueError, match="sequences="):
        TwoStageClassifier(LogisticRegression()).fit(X, y, groups=groups)
    with pytest.raises(ValueError, match="predict_proba"):
        TwoStageClassifier(LinearSVC()).fit(X, y, groups=groups, sequences=seq)
    with pytest.raises(ValueError, match="two subjects"):
        TwoStageClassifier(LogisticRegression()).fit(X, y, groups=np.zeros(len(y)), sequences=seq)


def test_tunes_its_stage_one_by_subject(chains_data):
    X, y, seq, groups = chains_data(1, n_rec=8, length=40)
    base = subject_search(LogisticRegression(), {"C": [0.01, 1.0]}, n_splits=2)
    model = TwoStageClassifier(base, inner_splits=2).fit(X, y, groups=groups, sequences=seq)
    assert model.stage1_.best_params_["C"] in (0.01, 1.0)
    assert model.predict(X, sequences=seq).shape == y.shape


def test_fit_evaluate_passes_sequences(dataset, tmp_path):
    windows = Flow(window=Window(size=2.0, step=1.0))(dataset)  # fingerprinted, so fitted models are cached
    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    cache = hd.Cache(tmp_path / "cache", models=True)
    folds = hd.Folds.make(windows, "kfold-2")
    flat = hd.fit_evaluate(windows, base, features="statistical", strategy=folds)
    crf = hd.fit_evaluate(windows, TwoStageClassifier(base, inner_splits=2), features="statistical", strategy=folds,
                          cache=cache)  # fmt: skip
    assert crf.report.pooled.segments is not None
    assert crf.report.pooled.segments.over_segmentation <= flat.report.pooled.segments.over_segmentation
    assert "segment_f1_50" in crf.summary().index
    assert isinstance(crf.model(0, cache), TwoStageClassifier)
