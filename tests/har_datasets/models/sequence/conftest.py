from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.special import logsumexp


def make_chains(seed, n_rec=12, length=200):
    """Recordings of three activities in runs of 10 to 40 windows, two noisy features; subjects cycle over six."""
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


def brute_force(E, A):
    """Marginals, the best path and log Z of one chain (unary scores ``E`` (T, K), transitions ``A``) by enumeration."""
    T, K = E.shape
    paths = list(itertools.product(range(K), repeat=T))
    scores = np.array([E[np.arange(T), list(p)].sum() + sum(A[p[t - 1], p[t]] for t in range(1, T)) for p in paths])
    weights = np.exp(scores - logsumexp(scores))
    marginals = np.zeros((T, K))
    for w, p in zip(weights, paths, strict=True):
        marginals[np.arange(T), list(p)] += w
    return marginals, list(paths[int(scores.argmax())]), float(logsumexp(scores))


@pytest.fixture
def chains_data():
    """``make_chains(seed, n_rec, length) -> (X, y, sequences, groups)``."""
    return make_chains


@pytest.fixture
def enumerate_chain():
    """``brute_force(E, A) -> (marginals, best path, log Z)`` of one chain by enumeration."""
    return brute_force
