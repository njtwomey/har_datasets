"""Chains of windows and exact inference on them: what the CRF and the HMM share.

A chain is the windows of one recording in time order (see :func:`~har_datasets.core.sequences.chains`). Inference
runs on many chains at once in a packed, time-major layout (:class:`Packed`): the chains sorted from longest to
shortest, then time step by time step the windows of every chain still running. Step ``t`` is a contiguous block of
rows, the chains alive at ``t`` are a prefix of those alive at ``t - 1``, and there is no padding: the recursions
touch each window once, however different the chains' lengths.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.special import logsumexp
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_consistent_length, column_or_1d

from har_datasets.core.sequences import chains
from har_datasets.core.types import FloatArray, IntArray

#: windows per group of chains decoded together (bounds the memory of prediction on very many windows)
DECODE_CELLS = 2**20
#: windows per block of the log-space pair counts (an array of this many K x K matrices)
_PAIR_BLOCK = 2**14


def chains_of(sequences: ArrayLike | None, n: int, who: str) -> list[IntArray]:
    """The chains (row indices in time order) of ``n`` windows from their ``sequences``.

    Raises:
        ValueError: Without ``sequences``, or with another shape than ``(n, 2)``.
    """
    if sequences is None:
        raise ValueError(
            f"{who} needs sequences= (Windows.sequences: recording and start time of every window); "
            "fit_evaluate passes it automatically"
        )
    seq = np.asarray(sequences, dtype=np.float64)
    if seq.shape != (n, 2):
        raise ValueError(f"sequences must have shape ({n}, 2), got {seq.shape}")
    return chains(seq[:, 0], seq[:, 1])


def pieces(parts: Sequence[IntArray], chunk: int) -> list[IntArray]:
    """Chains cut into pieces of at most ``chunk`` windows (for training)."""
    return [p[a : a + chunk] for p in parts for a in range(0, len(p), chunk)]


@dataclass(frozen=True)
class Packed:
    """Chains laid out time-major without padding (see the module docstring).

    Cell ``i`` of the layout is window ``rows[i]`` of chain ``chain[i]`` (chains numbered from the longest); the cells
    of time step ``t`` are ``offsets[t]:offsets[t + 1]``, one per chain still running, in chain order.
    """

    #: the window (row of the inputs) of every cell
    rows: IntArray
    #: start of every time step's cells, and the number of cells at the end
    offsets: IntArray
    #: the chain of every cell (0: the longest chain)
    chain: IntArray
    #: every chain's length, longest first
    lengths: IntArray
    #: chain ``b`` of the layout is ``parts[order[b]]``
    order: IntArray

    @classmethod
    def of(cls, parts: Sequence[IntArray]) -> Packed:
        """The layout of the chains ``parts`` (each a non-empty array of row indices in time order)."""
        lengths = np.array([len(p) for p in parts], dtype=np.intp)
        order = np.argsort(-lengths, kind="stable")
        lengths = lengths[order]
        T = int(lengths[0]) if len(lengths) else 0
        # chains running at step t: those longer than t, a prefix of the (descending) lengths
        active = len(lengths) - np.searchsorted(lengths[::-1], np.arange(T), side="right")
        offsets = np.concatenate(([0], np.cumsum(active))).astype(np.intp)
        step = np.repeat(np.arange(T), active)
        chain = np.arange(len(step)) - offsets[step]
        flat = np.concatenate([parts[b] for b in order]) if len(parts) else np.zeros(0, dtype=np.intp)
        starts = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.intp)
        rows = flat[starts[chain] + step].astype(np.intp)
        return cls(rows=rows, offsets=offsets, chain=chain.astype(np.intp), lengths=lengths, order=order)

    @property
    def n_steps(self) -> int:
        """Length of the longest chain."""
        return len(self.offsets) - 1

    @property
    def previous(self) -> IntArray:
        """For every cell after the first time step, the cell before it in its chain."""
        step = np.repeat(np.arange(1, self.n_steps), np.diff(self.offsets)[1:])
        prev: IntArray = self.offsets[step - 1] + self.chain[self.offsets[1] :]
        return prev

    @property
    def last(self) -> IntArray:
        """The last cell of every chain (in layout order)."""
        out: IntArray = self.offsets[self.lengths - 1] + np.arange(len(self.lengths))
        return out

    def by_part(self, per_chain: np.ndarray) -> np.ndarray:
        """A value per chain in layout order, put in the order of the ``parts`` the layout was made of."""
        out = np.empty_like(per_chain)
        out[self.order] = per_chain
        return out


def forward_backward(E: FloatArray, A: FloatArray, packed: Packed) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Forward-backward on chains in the packed layout.

    Works with rescaled probabilities (fast), and falls back to log space when the scores are so far apart that the
    probabilities underflow or overflow.

    Args:
        E: ``(cells, K)`` emission scores (log-potentials), one row per cell of ``packed``.
        A: ``(K, K)`` transition scores, from the previous label (rows) to the next (columns).
        packed: The layout.

    Returns:
        ``(log_z, marginals, pair_counts)``: the log partition function of every chain (in layout order), the label
        marginals of every cell and the expected transition counts summed over all chains.
    """
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):  # out of range: the log-space path takes over
        scaled = _scaled(E, A, packed)
    return scaled if scaled is not None else _log_space(E, A, packed)


def _scaled(E: FloatArray, A: FloatArray, packed: Packed) -> tuple[FloatArray, FloatArray, FloatArray] | None:
    """Scaled forward-backward (see :func:`forward_backward`); None if the scaled values leave the float range."""
    off = packed.offsets
    shift = E.max(axis=1)
    phi = np.exp(E - shift[:, None])
    top = float(A.max())
    M = np.exp(A - top)  # at most 1: the shift is added back to log_z once per transition
    alpha = np.empty_like(E)
    c = np.empty(len(E))
    first = slice(off[0], off[1])
    c[first] = phi[first].sum(1)
    alpha[first] = phi[first] / c[first, None]
    for t in range(1, packed.n_steps):
        lo, hi, before = off[t], off[t + 1], off[t - 1]
        a = (alpha[before : before + hi - lo] @ M) * phi[lo:hi]
        s = a.sum(1)
        if not ((s > 0).all() and np.isfinite(s).all()):
            return None
        c[lo:hi] = s
        alpha[lo:hi] = a / s[:, None]
    beta = np.ones_like(E)  # 1 at the last cell of every chain
    for t in range(packed.n_steps - 2, -1, -1):
        lo, nlo, nhi = off[t], off[t + 1], off[t + 2]
        beta[lo : lo + nhi - nlo] = ((phi[nlo:nhi] * beta[nlo:nhi]) @ M.T) / c[nlo:nhi, None]
    marginals = alpha * beta
    log_z = np.bincount(packed.chain, weights=np.log(c) + shift, minlength=len(packed.lengths))
    log_z += top * (packed.lengths - 1)
    later = slice(off[1], None)
    after = phi[later] * beta[later] / c[later, None]
    pairs = (alpha[packed.previous].T @ after) * M
    if not (np.isfinite(log_z).all() and np.isfinite(marginals).all() and np.isfinite(pairs).all()):
        return None
    return log_z, marginals, pairs


def _log_space(E: FloatArray, A: FloatArray, packed: Packed) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Forward-backward in log space (see :func:`forward_backward`): slower, but finite for any finite scores."""
    off, K = packed.offsets, E.shape[1]
    la = np.empty_like(E)
    la[off[0] : off[1]] = E[off[0] : off[1]]
    for t in range(1, packed.n_steps):
        lo, hi, before = off[t], off[t + 1], off[t - 1]
        la[lo:hi] = logsumexp(la[before : before + hi - lo, :, None] + A[None], axis=1) + E[lo:hi]
    log_z = logsumexp(la[packed.last], axis=1)
    lb = np.zeros_like(E)
    for t in range(packed.n_steps - 2, -1, -1):
        lo, nlo, nhi = off[t], off[t + 1], off[t + 2]
        lb[lo : lo + nhi - nlo] = logsumexp(A[None] + (E[nlo:nhi] + lb[nlo:nhi])[:, None, :], axis=2)
    marginals = np.exp(la + lb - log_z[packed.chain][:, None])
    pairs = np.zeros((K, K))
    prev, cells = packed.previous, np.arange(off[1], len(E))
    for a in range(0, len(cells), _PAIR_BLOCK):
        i, j = prev[a : a + _PAIR_BLOCK], cells[a : a + _PAIR_BLOCK]
        w = la[i, :, None] + A[None] + (E[j] + lb[j])[:, None, :] - log_z[packed.chain[j]][:, None, None]
        pairs += np.exp(w).sum(0)
    return log_z, marginals, pairs


def viterbi(E: FloatArray, A: FloatArray, packed: Packed) -> IntArray:
    """The most likely label of every cell, jointly along each chain (the Viterbi path)."""
    off, B = packed.offsets, len(packed.lengths)
    K = E.shape[1]
    delta = E[off[0] : off[1]].copy()  # one row per chain: its best score so far, kept once the chain has ended
    back = np.zeros((len(E), K), dtype=np.intp)
    for t in range(1, packed.n_steps):
        lo, hi = off[t], off[t + 1]
        scores = delta[: hi - lo, :, None] + A[None]
        best = scores.argmax(1)
        delta[: hi - lo] = np.take_along_axis(scores, best[:, None, :], 1)[:, 0] + E[lo:hi]
        back[lo:hi] = best
    path = np.empty(len(E), dtype=np.intp)
    current = delta.argmax(1) if B else np.zeros(0, dtype=np.intp)
    for t in range(packed.n_steps - 1, -1, -1):
        lo, hi = off[t], off[t + 1]
        path[lo:hi] = current[: hi - lo]
        if t:
            current[: hi - lo] = back[np.arange(lo, hi), current[: hi - lo]]
    return path


def groups(parts: Sequence[IntArray], cells: int = DECODE_CELLS) -> Iterator[list[IntArray]]:
    """Chains in groups of about ``cells`` windows, longest first (similar lengths decode together)."""
    order = sorted(range(len(parts)), key=lambda i: -len(parts[i]))
    group: list[IntArray] = []
    size = 0
    for i in order:
        if group and size + len(parts[i]) > cells:
            yield group
            group, size = [], 0
        group.append(parts[i])
        size += len(parts[i])
    if group:
        yield group


def decode(
    E: FloatArray,
    A: FloatArray,
    parts: Sequence[IntArray],
    *,
    marginals: bool = True,
    path: bool = True,
    cells: int = DECODE_CELLS,
) -> tuple[FloatArray | None, IntArray | None]:
    """Marginal probabilities ``(n, K)`` and the Viterbi label codes ``(n,)`` of every row of ``E``, as asked.

    Args:
        E: Emission scores of every window.
        A: Transition scores.
        parts: The chains (each window in exactly one).
        marginals: Compute the marginals.
        path: Compute the Viterbi path.
        cells: Windows per group of chains decoded together (see :func:`groups`).
    """
    proba = np.zeros_like(E) if marginals else None
    codes = np.zeros(len(E), dtype=np.intp) if path else None
    for group in groups(parts, cells):
        packed = Packed.of(group)
        scores = E[packed.rows]
        if proba is not None:
            proba[packed.rows] = forward_backward(scores, A, packed)[1]
        if codes is not None:
            codes[packed.rows] = viterbi(scores, A, packed)
    return proba, codes


# ---------------------------------------------------------------------------------------------- estimator helpers


def check_labels(y: ArrayLike, n: int) -> np.ndarray:
    """``y`` as a 1D array of class labels (kept in their own type), checked against ``n`` windows.

    Raises:
        ValueError: For continuous targets or a length other than ``n``.
    """
    ya: np.ndarray = column_or_1d(y, warn=True)
    check_classification_targets(ya)
    check_consistent_length(np.empty(n), ya)
    return ya


def as_matrix(X: ArrayLike, who: str) -> FloatArray:
    """``X`` as a float feature matrix.

    Raises:
        ValueError: If ``X`` is not two-dimensional.
    """
    if np.ndim(X) != 2:
        raise ValueError(f"{who} needs a feature matrix (n_windows, n_features), got shape {np.shape(X)}")
    return np.asarray(X, dtype=np.float64)


def transitions_frame(A: FloatArray, classes: np.ndarray) -> pd.DataFrame:
    """Transition scores as a table: rows are the previous label, columns the next."""
    return pd.DataFrame(A, index=pd.Index(classes, name="from"), columns=pd.Index(classes, name="to"))
