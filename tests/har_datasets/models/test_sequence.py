from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import har_datasets as hd
from har_datasets.core.sequences import chains
from har_datasets.flows import Flow, Window
from har_datasets.models import sequence as seqmod
from har_datasets.models.sequence import LinearChainCRF, TwoStageClassifier


def test_forward_backward_and_viterbi_match_brute_force():
    rng = np.random.default_rng(0)
    K, T = 3, 4
    E, A = rng.normal(size=(1, T, K)), rng.normal(size=(K, K))
    paths = list(itertools.product(range(K), repeat=T))
    scores = np.array(
        [sum(E[0, t, p[t]] for t in range(T)) + sum(A[p[t - 1], p[t]] for t in range(1, T)) for p in paths]
    )
    log_z, marginals, _ = seqmod._forward_backward(E, A, np.ones((1, T), dtype=bool))
    assert log_z[0] == pytest.approx(np.log(np.exp(scores).sum()))
    probs = np.exp(scores - log_z[0])
    expected = np.zeros((T, K))
    for pr, p in zip(probs, paths, strict=True):
        expected[np.arange(T), list(p)] += pr
    np.testing.assert_allclose(marginals[0], expected, atol=1e-12)
    assert seqmod._viterbi(E, A, np.ones((1, T), dtype=bool))[0].tolist() == list(paths[int(scores.argmax())])
    # a padded chain is the same chain
    mask = np.array([[True, True, False, False]])
    short = seqmod._forward_backward(E[:, :2], A, np.ones((1, 2), dtype=bool))
    padded = seqmod._forward_backward(E, A, mask)
    assert padded[0][0] == pytest.approx(short[0][0])
    np.testing.assert_allclose(padded[2], short[2])


def _chains_data(seed, n_rec=12, length=200):
    rng = np.random.default_rng(seed)
    X, y, seq, groups = [], [], [], []
    for rec in range(n_rec):
        lab: list[int] = []
        while len(lab) < length:
            lab += [int(rng.integers(3))] * int(rng.integers(10, 40))
        lab_a = np.array(lab[:length])
        X.append(np.array([[0, 0], [1.2, 0], [0, 1.2]])[lab_a] + rng.normal(size=(length, 2)))
        y.append(np.array(["a", "b", "c"])[lab_a])
        seq.append(np.column_stack([np.full(length, rec), np.arange(length, dtype=float)]))
        groups.append(np.full(length, f"s{rec % 6}"))
    return np.vstack(X), np.concatenate(y), np.vstack(seq), np.concatenate(groups)


@pytest.mark.parametrize("unary", ["temperature", "linear"])
def test_gradient(monkeypatch, unary):
    X, y, seq, _ = _chains_data(0, n_rec=3, length=40)
    U = np.log(np.clip(LogisticRegression().fit(X, y).predict_proba(X), 1e-4, 1))
    captured = {}

    def fake(fun, x0, **_):
        captured["f"], captured["x0"] = fun, x0

        class Result:
            x, success, message = x0, True, ""

        return Result()

    monkeypatch.setattr(seqmod, "minimize", fake)
    layout = seqmod._Layout(3, 3, 2, unary)
    codes = np.unique(y, return_inverse=True)[1]
    seqmod._train(np.hstack([U, X]), codes, chains(seq[:, 0], seq[:, 1]), layout, 1.0, 10, 16)
    f = captured["f"]
    theta = captured["x0"] + np.random.default_rng(1).normal(scale=0.1, size=len(captured["x0"]))
    np.testing.assert_allclose(f(theta)[1], approx_fprime(theta, lambda t: f(t)[0], 1e-6), atol=1e-5)


def test_two_stage_beats_stage_one():
    X, y, seq, groups = _chains_data(1)
    Xt, yt, seqt, _ = _chains_data(2)
    base = LogisticRegression()
    window_acc = (clone(base).fit(X, y).predict(Xt) == yt).mean()
    for kw in [{}, {"unary": "linear"}, {"use_features": True}, {"second": "hmm"}, {"decode": "marginal"}]:
        model = TwoStageClassifier(base, **kw).fit(X, y, groups=groups, sequences=seq)
        assert (model.predict(Xt, sequences=seqt) == yt).mean() > window_acc + 0.15, kw
        P = model.predict_proba(Xt, sequences=seqt)
        np.testing.assert_allclose(P.sum(1), 1)
        assert model.transitions_.shape == (3, 3)
    temperature = TwoStageClassifier(base).fit(X, y, groups=groups, sequences=seq).temperature_
    assert temperature is not None and temperature > 0
    crf = LinearChainCRF().fit(X, y, sequences=seq)
    assert (crf.predict(Xt, sequences=seqt) == yt).mean() > window_acc + 0.15
    assert np.diag(crf.transitions_.to_numpy()).min() > 0  # activities persist


def test_needs_sequences_and_probabilities():
    X, y, seq, groups = _chains_data(1, n_rec=4, length=30)
    with pytest.raises(ValueError, match="sequences="):
        TwoStageClassifier(LogisticRegression()).fit(X, y, groups=groups)
    from sklearn.svm import LinearSVC

    with pytest.raises(ValueError, match="predict_proba"):
        TwoStageClassifier(LinearSVC()).fit(X, y, groups=groups, sequences=seq)
    with pytest.raises(ValueError, match="two subjects"):
        TwoStageClassifier(LogisticRegression()).fit(X, y, groups=np.zeros(len(y)), sequences=seq)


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
    model = crf.model(0, cache)
    assert isinstance(model, TwoStageClassifier)
