from __future__ import annotations

import itertools

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from har_datasets.models.sequence import TwoStageClassifier, hmm


def test_count_matches_a_loop_over_pairs():
    codes = np.array([0, 0, 1, 2, 2, 0, 1])
    parts = [np.array([0, 1, 2]), np.array([3, 4]), np.array([5]), np.array([6])]
    log_transitions, log_prior = hmm.count(codes, parts, 3)
    counts = np.ones((3, 3))
    for part in parts:
        for a, b in itertools.pairwise(part):
            counts[codes[a], codes[b]] += 1
    np.testing.assert_allclose(np.exp(log_transitions), counts / counts.sum(1, keepdims=True))
    np.testing.assert_allclose(np.exp(log_prior), [3 / 7, 2 / 7, 2 / 7])
    flat, _ = hmm.count(codes, [np.array([i]) for i in range(7)], 3)  # no pairs: only the smoothing
    np.testing.assert_allclose(np.exp(flat), 1 / 3)


def test_emissions_add_the_prior_once_per_chain():
    P = np.array([[0.7, 0.3], [0.5, 0.5], [1.0, 0.0]])
    log_prior = np.log([0.25, 0.75])
    E = hmm.emissions(P, log_prior, [np.array([1, 0]), np.array([2])], floor=1e-3)
    np.testing.assert_allclose(E[0], np.log(P[0]) - log_prior)
    np.testing.assert_allclose(E[1], np.log(P[1]))  # first window of its chain
    np.testing.assert_allclose(E[2], np.log([1.0, 1e-3]))


def test_matches_brute_force_with_its_prior_and_one_window_chains(chains_data, enumerate_chain):
    X, y, seq, groups = chains_data(3, n_rec=6, length=60)
    model = TwoStageClassifier(LogisticRegression(), second="hmm").fit(X, y, groups=groups, sequences=seq)
    Xt = chains_data(4, n_rec=1, length=5)[0]
    seqt = np.array([[0, 0], [0, 1], [0, 2], [0, 3], [1, 0]], dtype=float)  # a chain of four, and one of one window
    P = np.clip(model.stage1_proba(Xt), model.floor, 1.0)
    E = np.log(P[:4]) - model.log_prior_
    E[0] += model.log_prior_  # the prior enters once per chain, at its first window
    expected, best, _ = enumerate_chain(E, model.log_transitions_)
    proba = model.predict_proba(Xt, sequences=seqt)
    np.testing.assert_allclose(proba[:4], expected, atol=1e-10)
    assert model.predict(Xt, sequences=seqt)[:4].tolist() == model.classes_[best].tolist()
    np.testing.assert_allclose(proba[4], P[4] / P[4].sum(), atol=1e-12)  # alone, a window keeps stage 1's belief
    assert np.exp(model.log_prior_).sum() == pytest.approx(1)
