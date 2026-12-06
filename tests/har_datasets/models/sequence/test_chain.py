from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.special import logsumexp

from har_datasets.models.sequence.chain import (
    Packed,
    chains_of,
    decode,
    forward_backward,
    groups,
    pieces,
    viterbi,
)


def _reference(E, A):
    """Forward-backward and Viterbi on one chain, in log space, one step at a time: the plain textbook recursions."""
    T, K = E.shape
    la, lb = np.zeros((T, K)), np.zeros((T, K))
    la[0] = E[0]
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None] + A, axis=0) + E[t]
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(A + (E[t + 1] + lb[t + 1])[None, :], axis=1)
    log_z = float(logsumexp(la[-1]))
    pairs = sum(
        (np.exp(la[t - 1][:, None] + A + (E[t] + lb[t])[None, :] - log_z) for t in range(1, T)), np.zeros((K, K))
    )
    delta, back = E[0].copy(), np.zeros((T, K), dtype=int)
    for t in range(1, T):
        scores = delta[:, None] + A
        back[t] = scores.argmax(0)
        delta = scores.max(0) + E[t]
    path = [int(delta.argmax())]
    for t in range(T - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return log_z, np.exp(la + lb - log_z), pairs, path[::-1]


def _ragged(rng, n_chains=25, longest=40):
    """Chains of random lengths whose windows are scattered over the rows."""
    lengths = rng.integers(1, longest, n_chains)
    perm = rng.permutation(int(lengths.sum()))
    bounds = np.concatenate([[0], np.cumsum(lengths)])
    return [np.sort(perm[a:b]) for a, b in itertools.pairwise(bounds)]


def test_packed_layout_is_time_major_without_padding():
    parts = [np.array([10, 11]), np.array([0, 1, 2, 3, 4]), np.array([7, 8, 9])]
    packed = Packed.of(parts)
    assert packed.lengths.tolist() == [5, 3, 2] and packed.order.tolist() == [1, 2, 0]
    assert packed.offsets.tolist() == [0, 3, 6, 8, 9, 10]  # chains running per step: 3, 3, 2, 1, 1
    assert packed.rows.tolist() == [0, 7, 10, 1, 8, 11, 2, 9, 3, 4]
    assert packed.chain.tolist() == [0, 1, 2, 0, 1, 2, 0, 1, 0, 0]
    assert packed.rows[packed.previous].tolist() == [0, 7, 10, 1, 8, 2, 3]  # the window before, in its own chain
    assert packed.rows[packed.last].tolist() == [4, 9, 11]
    assert packed.by_part(np.array([50, 30, 20])).tolist() == [20, 50, 30]
    assert packed.n_steps == 5


def test_forward_backward_and_viterbi_match_brute_force(enumerate_chain):
    rng = np.random.default_rng(0)
    E, A = rng.normal(size=(4, 3)), rng.normal(size=(3, 3))
    packed = Packed.of([np.arange(4)])
    log_z, marginals, _ = forward_backward(E, A, packed)
    expected, best, z = enumerate_chain(E, A)
    assert log_z[0] == pytest.approx(z)
    np.testing.assert_allclose(marginals, expected, atol=1e-12)
    assert viterbi(E, A, packed).tolist() == best


@pytest.mark.parametrize(("scale", "transition"), [(1.0, 1.0), (60.0, 1.0), (1.0, 400.0), (800.0, 710.0)])
def test_matches_the_reference_on_ragged_chains(scale, transition):
    """Many chains of different lengths at once give each chain's own result, however extreme the scores."""
    rng = np.random.default_rng(1)
    parts = _ragged(rng)
    n, K = sum(len(p) for p in parts), 4
    E, A = scale * rng.normal(size=(n, K)), transition * rng.normal(size=(K, K))
    packed = Packed.of(parts)
    log_z, marginals, pairs = forward_backward(E[packed.rows], A, packed)
    path = viterbi(E[packed.rows], A, packed)
    log_z = packed.by_part(log_z)
    expected_pairs = np.zeros((K, K))
    for b, part in enumerate(parts):
        z, m, pr, best = _reference(E[part], A)
        assert log_z[b] == pytest.approx(z, rel=1e-12, abs=1e-9)
        cells = np.flatnonzero(np.isin(packed.rows, part))
        cells = cells[np.argsort(packed.rows[cells])]  # in time order (the chain's rows are sorted)
        np.testing.assert_allclose(marginals[cells], m, atol=1e-9)
        assert path[cells].tolist() == best
        expected_pairs += pr
    np.testing.assert_allclose(pairs, expected_pairs, atol=1e-8)
    assert pairs.sum() == pytest.approx(n - len(parts))  # one expected transition per consecutive pair


def test_extreme_scores_stay_finite_and_exact(enumerate_chain):
    """Scores that overflow the scaled recursion fall back to log space, which stays exact."""
    rng = np.random.default_rng(3)
    E, A = 800.0 * rng.normal(size=(8, 3)), 710.0 * rng.normal(size=(3, 3))
    parts = [np.arange(5), np.arange(5, 8)]
    packed = Packed.of(parts)
    log_z, marginals, pairs = forward_backward(E[packed.rows], A, packed)
    assert np.isfinite(log_z).all() and np.isfinite(marginals).all() and np.isfinite(pairs).all()
    proba, _ = decode(E, A, parts, path=False)
    for b, part in enumerate(parts):
        expected, _, z = enumerate_chain(E[part], A)
        assert log_z[b] == pytest.approx(z, rel=1e-9)
        np.testing.assert_allclose(proba[part], expected, atol=1e-9)


def test_decoding_in_groups_changes_nothing():
    rng = np.random.default_rng(2)
    parts = _ragged(rng, n_chains=30)
    n = sum(len(p) for p in parts)
    E, A = rng.normal(size=(n, 3)), rng.normal(size=(3, 3))
    proba, codes = decode(E, A, parts)
    small = list(groups(parts, cells=20))
    assert len(small) > 5 and sorted(int(p[0]) for g in small for p in g) == sorted(int(p[0]) for p in parts)
    assert all(sum(len(p) for p in g) <= 20 or len(g) == 1 for g in small)
    proba_small, codes_small = decode(E, A, parts, cells=20)
    np.testing.assert_allclose(proba_small, proba, atol=1e-12)
    assert (codes_small == codes).all()
    assert decode(E, A, parts, marginals=False)[0] is None and decode(E, A, parts, path=False)[1] is None


def test_chains_and_pieces():
    seq = np.array([[0, 2.0], [0, 0.0], [1, 0.0], [0, 1.0]])
    assert [p.tolist() for p in chains_of(seq, 4, "M")] == [[1, 3, 0], [2]]
    with pytest.raises(ValueError, match="M needs sequences="):
        chains_of(None, 4, "M")
    with pytest.raises(ValueError, match=r"shape \(3, 2\)"):
        chains_of(seq, 3, "M")
    assert [p.tolist() for p in pieces([np.arange(5), np.arange(5, 7)], 2)] == [[0, 1], [2, 3], [4], [5, 6]]
