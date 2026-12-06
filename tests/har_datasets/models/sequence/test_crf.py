from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from har_datasets.core.sequences import chains
from har_datasets.models.sequence import LinearChainCRF
from har_datasets.models.sequence.chain import pieces
from har_datasets.models.sequence.crf import _Layout, objective


def _inputs(X, y, unary):
    U = np.log(np.clip(LogisticRegression().fit(X, y).predict_proba(X), 1e-4, 1))
    return (np.hstack([U, X]), _Layout(3, 3, 2, unary)) if unary else (X, _Layout(3, 0, 2))


@pytest.mark.parametrize("unary", ["temperature", "linear", None])
def test_gradient(chains_data, unary):
    X, y, seq, _ = chains_data(0, n_rec=3, length=40)
    U, layout = _inputs(X, y, unary)
    codes = np.unique(y, return_inverse=True)[1]
    f = objective(U, codes, chains(seq[:, 0], seq[:, 1]), layout, 1.0, 16)
    theta = layout.initial() + np.random.default_rng(1).normal(scale=0.1, size=len(layout.initial()))
    np.testing.assert_allclose(f(theta)[1], approx_fprime(theta, lambda t: f(t)[0], 1e-6), atol=1e-5)


def test_objective_is_the_penalised_likelihood_of_the_pieces(enumerate_chain):
    """The packed objective is the negative log-likelihood of every piece (by enumeration) plus the penalty."""
    rng = np.random.default_rng(0)
    U, codes = rng.normal(size=(11, 5)), rng.integers(0, 3, 11)
    layout = _Layout(3, 3, 2, "linear")
    parts = [np.arange(8), np.arange(8, 11)]
    C, chunk = 2.0, 4
    theta = layout.initial() + rng.normal(scale=0.3, size=len(layout.initial()))
    p = layout.unpack(theta)
    E, A = layout.emissions(p, U), p["A"]
    nll = 0.0
    for piece in pieces(parts, chunk):  # pieces of 4, 4 and 3 windows
        _, _, log_z = enumerate_chain(E[piece], A)
        true = codes[piece]
        nll += log_z - E[piece, true].sum() - A[true[:-1], true[1:]].sum()
    expected = (nll + layout.penalty(p)[0] / C) / len(codes)
    assert objective(U, codes, parts, layout, C, chunk)(theta)[0] == pytest.approx(expected, rel=1e-12)


def test_learns_persistent_activities(chains_data):
    X, y, seq, _ = chains_data(1)
    Xt, yt, seqt, _ = chains_data(2)
    window_acc = (LogisticRegression().fit(X, y).predict(Xt) == yt).mean()
    crf = LinearChainCRF().fit(X, y, sequences=seq)
    assert (crf.predict(Xt, sequences=seqt) == yt).mean() > window_acc + 0.15
    assert np.diag(crf.transitions_.to_numpy()).min() > 0  # activities persist
    assert crf.transitions_.index.name == "from" and crf.transitions_.columns.tolist() == ["a", "b", "c"]


def test_longer_pieces_change_the_fit_but_not_the_layout(chains_data):
    X, y, seq, _ = chains_data(3, n_rec=4, length=60)
    short = LinearChainCRF(max_iter=30, chunk=8).fit(X, y, sequences=seq)
    whole = clone(short).set_params(chunk=1000).fit(X, y, sequences=seq)
    assert short.theta_.shape == whole.theta_.shape and not np.allclose(short.theta_, whole.theta_)
