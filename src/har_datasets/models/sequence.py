"""Sequence models: classifiers that use the order of windows in time.

Windows of one recording are not independent: activities last, and some tend to follow others. A sequence
model labels a whole chain of windows (see :mod:`har_datasets.core.sequences`) jointly instead of one window at
a time.

* :class:`TwoStageClassifier`: any probabilistic classifier, then a linear-chain CRF on its predicted
  probabilities (Hoefel and Elkan, 2008), or an HMM-style smoother as a baseline.
* :class:`LinearChainCRF`: a linear-chain conditional random field directly on window features.

Both are scikit-learn classifiers whose ``fit``, ``predict`` and ``predict_proba`` take ``sequences=``, the
``(n, 2)`` array of :attr:`~har_datasets.core.windows.Windows.sequences`. :func:`~har_datasets.fit_evaluate`
passes it automatically, so::

    crf = TwoStageClassifier(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))
    result = hd.fit_evaluate(windows, crf, features="hand_crafted", strategy=folds)

The CRF is trained by maximum likelihood (L-BFGS, an L2 penalty of strength ``1 / C``), with exact
forward-backward inference; ``predict`` returns the most likely sequence of labels (Viterbi) and
``predict_proba`` each window's marginal probabilities. Chains are cut into pieces of at most ``chunk`` windows
for training (transitions are local, and short pieces train much faster), never for prediction.

Reference:
    G. Hoefel and C. Elkan. Learning a two-stage SVM/CRF sequence classifier. CIKM, 2008.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import GroupKFold

from har_datasets.core.sequences import chains
from har_datasets.core.types import FloatArray, IntArray, StrArray
from har_datasets.logging import logger

type Unary = Literal["temperature", "linear"]
#: padded (chains x time) cells per inference batch
BATCH_CELLS = 2**16


# ---------------------------------------------------------------------------------------------- inference


def _forward_backward(E: FloatArray, A: FloatArray, mask: np.ndarray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Scaled forward-backward on a batch of padded chains.

    Args:
        E: ``(B, T, K)`` emission scores (log-potentials); padded cells are ignored.
        A: ``(K, K)`` transition scores, from the previous label (rows) to the next (columns).
        mask: ``(B, T)`` True on real cells (each chain is a prefix).

    Returns:
        ``(log_z, marginals, pair_counts)``: the log partition function of every chain ``(B,)``, the label
        marginals ``(B, T, K)`` (zero on padding) and the expected transition counts summed over the batch.
    """
    B, T, _ = E.shape
    shift = E.max(axis=2)
    phi = np.exp(E - shift[..., None])
    M = np.exp(A)
    alpha = np.empty_like(E)
    c = np.ones((B, T))
    a = phi[:, 0]
    c[:, 0] = a.sum(1)
    alpha[:, 0] = a / c[:, 0, None]
    for t in range(1, T):
        a = (alpha[:, t - 1] @ M) * phi[:, t]
        s = a.sum(1)
        valid = mask[:, t]
        c[:, t] = np.where(valid, s, 1.0)
        alpha[:, t] = np.where(valid[:, None], a / s[:, None], alpha[:, t - 1])
    beta = np.ones_like(E)
    for t in range(T - 2, -1, -1):
        b = ((phi[:, t + 1] * beta[:, t + 1]) @ M.T) / c[:, t + 1, None]
        beta[:, t] = np.where(mask[:, t + 1, None], b, 1.0)
    marginals = alpha * beta * mask[..., None]
    log_z = ((np.log(c) + shift) * mask).sum(1)
    after = phi[:, 1:] * beta[:, 1:] / c[:, 1:, None] * mask[:, 1:, None]
    pairs = np.einsum("bti,btj->ij", alpha[:, :-1], after) * M
    return log_z, marginals, pairs


def _viterbi(E: FloatArray, A: FloatArray, mask: np.ndarray) -> IntArray:
    """The most likely label sequence of every padded chain, ``(B, T)`` (padding repeats the last label)."""
    B, T, K = E.shape
    delta = E[:, 0].copy()
    back = np.zeros((B, T, K), dtype=np.intp)
    keep = np.broadcast_to(np.arange(K), (B, K))
    for t in range(1, T):
        scores = delta[:, :, None] + A[None]
        best = scores.argmax(1)
        new = np.take_along_axis(scores, best[:, None, :], 1)[:, 0] + E[:, t]
        valid = mask[:, t, None]
        delta = np.where(valid, new, delta)
        back[:, t] = np.where(valid, best, keep)
    path = np.empty((B, T), dtype=np.intp)
    last = delta.argmax(1)
    path[:, T - 1] = last
    rows = np.arange(B)
    for t in range(T - 1, 0, -1):
        last = back[rows, t, last]
        path[:, t - 1] = last
    return path


def _pad(pieces: Sequence[IntArray]) -> tuple[IntArray, np.ndarray]:
    """Row indices ``(B, T)`` (0 on padding) and the mask of real cells."""
    T = max(len(p) for p in pieces)
    idx = np.zeros((len(pieces), T), dtype=np.intp)
    mask = np.zeros((len(pieces), T), dtype=bool)
    for b, p in enumerate(pieces):
        idx[b, : len(p)] = p
        mask[b, : len(p)] = True
    return idx, mask


def _batches(parts: Sequence[IntArray]) -> Iterator[tuple[IntArray, np.ndarray]]:
    """Chains grouped by similar length into padded batches of about :data:`BATCH_CELLS` cells."""
    order = sorted(range(len(parts)), key=lambda i: -len(parts[i]))
    batch: list[IntArray] = []
    for i in order:
        if batch and (len(batch) + 1) * len(batch[0]) > BATCH_CELLS:
            yield _pad(batch)
            batch = []
        batch.append(parts[i])
    if batch:
        yield _pad(batch)


def _pieces(parts: Sequence[IntArray], chunk: int) -> list[IntArray]:
    """Chains cut into pieces of at most ``chunk`` windows (for training)."""
    return [p[a : a + chunk] for p in parts for a in range(0, len(p), chunk)]


# ---------------------------------------------------------------------------------------------- parameters


@dataclass(frozen=True)
class _Layout:
    """How inputs become emission scores: ``E = g(log-probabilities) + features @ V + b``.

    The first ``n_proba`` input columns are log-probabilities of the classes (stage-1 outputs), scaled by one
    learned factor (``"temperature"``) or mapped by a full matrix (``"linear"``, penalised towards the
    identity); the other ``n_features`` columns are mapped linearly (penalised towards zero).
    """

    n_classes: int
    n_proba: int
    n_features: int
    unary: Unary = "linear"

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        K = self.n_classes
        out: dict[str, tuple[int, ...]] = {}
        if self.n_proba:
            out["scale"] = (1,) if self.unary == "temperature" else (K, K)
        if self.n_features:
            out["V"] = (self.n_features, K)
        out["b"] = (K,)
        out["A"] = (K, K)
        return out

    def initial(self) -> FloatArray:
        """Start from the stage-1 probabilities as they are, no feature weights and flat transitions."""
        parts = [
            (np.ones(1) if shape == (1,) else np.eye(self.n_classes).ravel())
            if name == "scale" else np.zeros(int(np.prod(shape)))
            for name, shape in self.shapes.items()
        ]  # fmt: skip
        return np.concatenate(parts)

    def unpack(self, theta: FloatArray) -> dict[str, FloatArray]:
        out, i = {}, 0
        for name, shape in self.shapes.items():
            n = int(np.prod(shape))
            out[name] = theta[i : i + n].reshape(shape)
            i += n
        return out

    def emissions(self, p: dict[str, FloatArray], U: FloatArray) -> FloatArray:
        E = np.tile(p["b"], (len(U), 1))
        if self.n_proba:
            L = U[:, : self.n_proba]
            E += p["scale"][0] * L if self.unary == "temperature" else L @ p["scale"]
        if self.n_features:
            E += U[:, self.n_proba :] @ p["V"]
        return E

    def penalty(self, p: dict[str, FloatArray]) -> tuple[float, dict[str, FloatArray]]:
        """Half the squared L2 norm (of the scale matrix's distance from the identity) and its gradient."""
        value, grads = 0.0, {}
        for name, w in p.items():
            if name == "scale" and self.unary == "temperature":
                grads[name] = np.zeros_like(w)
                continue
            d = w - np.eye(self.n_classes) if name == "scale" else w
            value += 0.5 * float((d * d).sum())
            grads[name] = d
        return value, grads

    def gradient(
        self, p: dict[str, FloatArray], U: FloatArray, dE: FloatArray, dA: FloatArray
    ) -> dict[str, FloatArray]:
        out: dict[str, FloatArray] = {}
        if self.n_proba:
            L = U[:, : self.n_proba]
            out["scale"] = np.array([(dE * L).sum()]) if self.unary == "temperature" else L.T @ dE
        if self.n_features:
            out["V"] = U[:, self.n_proba :].T @ dE
        out["b"] = dE.sum(0)
        out["A"] = dA
        return out

    def pack(self, grads: dict[str, FloatArray]) -> FloatArray:
        return np.concatenate([grads[name].ravel() for name in self.shapes])


def _train(
    U: FloatArray, codes: IntArray, parts: Sequence[IntArray], layout: _Layout, C: float, max_iter: int, chunk: int
) -> FloatArray:
    """Maximum-likelihood CRF parameters (L-BFGS) on chains of inputs ``U`` with label codes ``codes``."""
    idx, mask = _pad(_pieces(parts, chunk))
    K, n = layout.n_classes, int(mask.sum())
    Y = codes[idx]
    onehot = np.zeros((*Y.shape, K))
    np.put_along_axis(onehot, Y[..., None], 1.0, axis=2)
    onehot *= mask[..., None]
    step = mask[:, 1:]
    counts = np.zeros((K, K))
    np.add.at(counts, (Y[:, :-1][step], Y[:, 1:][step]), 1.0)
    rows = idx[mask]

    def objective(theta: FloatArray) -> tuple[float, FloatArray]:
        p = layout.unpack(theta)
        E = layout.emissions(p, U)[idx] * mask[..., None]
        log_z, marginals, pairs = _forward_backward(E, p["A"], mask)
        nll = float(log_z.sum() - (E * onehot).sum() - (p["A"] * counts).sum())
        dE = np.zeros((len(U), K))
        dE[rows] = (marginals - onehot)[mask]
        reg, reg_grad = layout.penalty(p)
        grads = layout.gradient(p, U, dE, pairs - counts)
        total = {k: grads[k] + reg_grad[k] / C for k in grads}
        return (nll + reg / C) / n, layout.pack(total) / n

    result = minimize(objective, layout.initial(), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    if not result.success:
        logger.debug("CRF optimisation stopped: {}", result.message)
    theta: FloatArray = result.x
    return theta


def _decode(E: FloatArray, A: FloatArray, parts: Sequence[IntArray], viterbi: bool) -> FloatArray | IntArray:
    """Marginal probabilities ``(n, K)``, or the Viterbi label codes ``(n,)``, of every row of ``E``."""
    out: FloatArray | IntArray = np.zeros(len(E), dtype=np.intp) if viterbi else np.zeros_like(E)
    for idx, mask in _batches(parts):
        batch = E[idx] * mask[..., None]
        if viterbi:
            out[idx[mask]] = _viterbi(batch, A, mask)[mask]
        else:
            out[idx[mask]] = _forward_backward(batch, A, mask)[1][mask]
    return out


# ---------------------------------------------------------------------------------------------- helpers


def _chains_of(sequences: ArrayLike | None, n: int, who: str) -> list[IntArray]:
    if sequences is None:
        raise ValueError(
            f"{who} needs sequences= (Windows.sequences: recording and start time of every window); "
            "fit_evaluate passes it automatically"
        )
    seq = np.asarray(sequences, dtype=np.float64)
    if seq.shape != (n, 2):
        raise ValueError(f"sequences must have shape ({n}, 2), got {seq.shape}")
    return chains(seq[:, 0], seq[:, 1])


def _as_2d(X: ArrayLike, who: str) -> FloatArray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"{who} needs a feature matrix (n_windows, n_features), got shape {X.shape}")
    return X


def _accepts_groups(est: object) -> bool:
    fit = getattr(est, "fit", None)
    return fit is not None and "groups" in inspect.signature(fit).parameters


def _transitions(A: FloatArray, classes: StrArray) -> pd.DataFrame:
    return pd.DataFrame(A, index=pd.Index(classes, name="from"), columns=pd.Index(classes, name="to"))


# ---------------------------------------------------------------------------------------------- estimators


class LinearChainCRF(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """A linear-chain conditional random field on window features.

    Emission scores are a linear function of the (standardised) features, plus a learned score for every
    transition between consecutive windows' labels.

    Args:
        C: Inverse L2 penalty (larger: weaker penalty), as in scikit-learn's ``LogisticRegression``.
        max_iter: L-BFGS iterations.
        chunk: Training chains are cut into pieces of at most this many windows.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 200, chunk: int = 128) -> None:
        self.C = C
        self.max_iter = max_iter
        self.chunk = chunk

    def _inputs(self, X: ArrayLike) -> FloatArray:
        U: FloatArray = (_as_2d(X, type(self).__name__) - self.mean_) / self.scale_
        return U

    def fit(self, X: ArrayLike, y: ArrayLike, sequences: ArrayLike | None = None) -> Self:
        """Fit on windows in time order.

        Args:
            X: Features ``(n_windows, n_features)``.
            y: Labels.
            sequences: :attr:`Windows.sequences` of these windows.

        Returns:
            self
        """
        Xa = _as_2d(X, type(self).__name__)
        parts = _chains_of(sequences, len(Xa), type(self).__name__)
        self.classes_, codes = np.unique(np.asarray(y).astype(str), return_inverse=True)
        self.mean_ = Xa.mean(0)
        self.scale_ = np.where(Xa.std(0) > 0, Xa.std(0), 1.0)
        self.layout_ = _Layout(len(self.classes_), 0, Xa.shape[1])
        self.theta_ = _train(self._inputs(Xa), codes, parts, self.layout_, self.C, self.max_iter, self.chunk)
        return self

    def _scores(self, X: ArrayLike, sequences: ArrayLike | None) -> tuple[FloatArray, FloatArray, list[IntArray]]:
        U = self._inputs(X)
        p = self.layout_.unpack(self.theta_)
        return self.layout_.emissions(p, U), p["A"], _chains_of(sequences, len(U), type(self).__name__)

    def predict_proba(self, X: ArrayLike, sequences: ArrayLike | None = None) -> FloatArray:
        """Marginal probability of every class for every window, given its whole chain."""
        E, A, parts = self._scores(X, sequences)
        return np.asarray(_decode(E, A, parts, viterbi=False), dtype=np.float64)

    def predict(self, X: ArrayLike, sequences: ArrayLike | None = None) -> StrArray:
        """The most likely sequence of labels of every chain (Viterbi)."""
        E, A, parts = self._scores(X, sequences)
        out: StrArray = self.classes_[np.asarray(_decode(E, A, parts, viterbi=True), dtype=np.intp)]
        return out

    @property
    def transitions_(self) -> pd.DataFrame:
        """Learned transition scores (rows: previous label, columns: next)."""
        return _transitions(self.layout_.unpack(self.theta_)["A"], self.classes_)


class TwoStageClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """A probabilistic classifier per window, then a sequence model on its predicted probabilities.

    Stage 1 (``base``) is any classifier with ``predict_proba``. Stage 2 learns how far to trust those
    probabilities and how activities follow each other, so it must be trained on probabilities stage 1 gives
    for windows it was *not* fitted on (otherwise it learns to trust overfitted, overconfident outputs). As in
    Hoefel and Elkan (2008), training therefore has two steps:

    1. Inner cross-validation over the training subjects (``groups``; recordings without them) gives
       held-out stage-1 probabilities for every training window; stage 2 is trained on those.
    2. Stage 1 is refitted on all training windows, and its probabilities on new windows go through stage 2.

    Stage 2 (``second``):

    * ``"crf"``: a linear-chain CRF whose emission scores are the log-probabilities scaled by one learned
      factor, an inverse temperature (``unary="temperature"``), or mapped by a learned matrix (``"linear"``),
      plus a learned bias per class, optionally the window features too (``use_features=True``, needs a
      feature matrix), and a learned score for every transition.
    * ``"hmm"``: no learning beyond counting: the probabilities divided by the class priors serve as HMM
      likelihoods, with transition probabilities counted from the training labels. A baseline showing what
      plain temporal smoothing gives.

    Args:
        base: Stage-1 classifier (cloned; it receives ``groups=`` too if its ``fit`` takes it).
        second: ``"crf"`` or ``"hmm"``.
        unary: How the CRF uses the log-probabilities: ``"temperature"`` or ``"linear"``.
        use_features: Also give the CRF the (standardised) input features.
        inner_splits: Subject-wise inner folds for the held-out stage-1 probabilities.
        C: Inverse L2 penalty of the CRF.
        max_iter: L-BFGS iterations of the CRF.
        chunk: Training chains are cut into pieces of at most this many windows.
        decode: ``"viterbi"`` (the most likely sequence) or ``"marginal"`` (each window's most likely label).
        floor: Probabilities are clipped to at least this before taking logs.
    """

    def __init__(
        self,
        base: object,
        second: Literal["crf", "hmm"] = "crf",
        unary: Unary = "temperature",
        use_features: bool = False,
        inner_splits: int = 3,
        C: float = 1.0,
        max_iter: int = 200,
        chunk: int = 128,
        decode: Literal["viterbi", "marginal"] = "viterbi",
        floor: float = 1e-4,
    ) -> None:
        self.base = base
        self.second = second
        self.unary = unary
        self.use_features = use_features
        self.inner_splits = inner_splits
        self.C = C
        self.max_iter = max_iter
        self.chunk = chunk
        self.decode = decode
        self.floor = floor

    # -- stage 1

    def _fit_base(self, X: np.ndarray, y: StrArray, groups: np.ndarray | None) -> object:
        est = clone(self.base)
        if not hasattr(est, "predict_proba"):
            raise ValueError(f"Stage 1 ({type(est).__name__}) must have predict_proba")
        if groups is not None and _accepts_groups(est):
            est.fit(X, y, groups=groups)
        else:
            est.fit(X, y)
        return est

    def _proba(self, est: object, X: np.ndarray) -> FloatArray:
        """Stage-1 probabilities aligned with ``classes_`` (classes stage 1 never saw get 0)."""
        raw = np.asarray(est.predict_proba(X), dtype=np.float64)  # type: ignore[attr-defined]
        out = np.zeros((len(raw), len(self.classes_)))
        cols = np.searchsorted(self.classes_, np.asarray(est.classes_).astype(str))  # type: ignore[attr-defined]
        out[:, cols] = raw
        return out

    def stage1_proba(self, X: ArrayLike) -> FloatArray:
        """Stage-1 probabilities (before the sequence model) of every window."""
        return self._proba(self.stage1_, np.asarray(X))

    # -- stage 2 inputs

    def _inputs(self, P: FloatArray, X: np.ndarray) -> FloatArray:
        L = np.log(np.clip(P, self.floor, 1.0))
        if not self.use_features:
            return L
        F = (_as_2d(X, "use_features=True") - self.mean_) / self.scale_
        return np.hstack([L, F])

    def fit(
        self, X: ArrayLike, y: ArrayLike, groups: ArrayLike | None = None, sequences: ArrayLike | None = None
    ) -> Self:
        """Fit both stages (see the class docstring).

        Args:
            X: Inputs of stage 1 (features, or windows if stage 1 takes them).
            y: Labels.
            groups: Subject of every window, for the inner cross-validation.
            sequences: :attr:`Windows.sequences` of these windows.

        Returns:
            self

        Raises:
            ValueError: Without ``sequences``, or with fewer than two subjects (recordings) to hold out.
        """
        Xa = np.asarray(X)
        ya = np.asarray(y).astype(str)
        g = None if groups is None else np.asarray(groups)
        parts = _chains_of(sequences, len(ya), type(self).__name__)
        self.classes_, codes = np.unique(ya, return_inverse=True)
        K = len(self.classes_)
        if self.second == "hmm":
            self.stage1_ = self._fit_base(Xa, ya, g)
            counts = np.ones((K, K))  # add-one smoothing
            for p in parts:
                np.add.at(counts, (codes[p[:-1]], codes[p[1:]]), 1.0)
            self.log_transitions_ = np.log(counts / counts.sum(1, keepdims=True))
            self.log_prior_ = np.log(np.bincount(codes, minlength=K) / len(codes))
            return self
        if self.use_features:
            F = _as_2d(Xa, "use_features=True")
            self.mean_ = F.mean(0)
            self.scale_ = np.where(F.std(0) > 0, F.std(0), 1.0)
        split_on = g if g is not None else np.asarray(sequences, dtype=np.float64)[:, 0]
        n_splits = min(self.inner_splits, len(np.unique(split_on)))
        if n_splits < 2:
            raise ValueError(
                "TwoStageClassifier needs at least two subjects (or recordings) for held-out stage-1 outputs"
            )
        held_out = np.zeros((len(ya), K))
        for train, test in GroupKFold(n_splits=n_splits).split(Xa, ya, split_on):
            est = self._fit_base(Xa[train], ya[train], None if g is None else g[train])
            held_out[test] = self._proba(est, Xa[test])
        n_features = Xa.shape[1] if self.use_features else 0
        self.layout_ = _Layout(K, K, n_features, self.unary)
        U = self._inputs(held_out, Xa)
        self.theta_ = _train(U, codes, parts, self.layout_, self.C, self.max_iter, self.chunk)
        self.stage1_ = self._fit_base(Xa, ya, g)
        return self

    def _scores(self, X: ArrayLike, sequences: ArrayLike | None) -> tuple[FloatArray, FloatArray, list[IntArray]]:
        Xa = np.asarray(X)
        parts = _chains_of(sequences, len(Xa), type(self).__name__)
        P = self._proba(self.stage1_, Xa)
        if self.second == "hmm":
            E = np.log(np.clip(P, self.floor, 1.0)) - self.log_prior_
            return E, self.log_transitions_, parts
        p = self.layout_.unpack(self.theta_)
        return self.layout_.emissions(p, self._inputs(P, Xa)), p["A"], parts

    def predict_proba(self, X: ArrayLike, sequences: ArrayLike | None = None) -> FloatArray:
        """Marginal probability of every class for every window, given its whole chain."""
        E, A, parts = self._scores(X, sequences)
        return np.asarray(_decode(E, A, parts, viterbi=False), dtype=np.float64)

    def predict(self, X: ArrayLike, sequences: ArrayLike | None = None) -> StrArray:
        """Labels: the most likely sequence of every chain (``decode="viterbi"``) or each window's most likely one."""
        E, A, parts = self._scores(X, sequences)
        if self.decode == "marginal":
            codes = np.asarray(_decode(E, A, parts, viterbi=False)).argmax(1)
        else:
            codes = np.asarray(_decode(E, A, parts, viterbi=True), dtype=np.intp)
        out: StrArray = self.classes_[codes]
        return out

    @property
    def transitions_(self) -> pd.DataFrame:
        """Transition scores (CRF) or log-probabilities (HMM): rows are the previous label, columns the next."""
        A = self.log_transitions_ if self.second == "hmm" else self.layout_.unpack(self.theta_)["A"]
        return _transitions(A, self.classes_)

    @property
    def temperature_(self) -> float | None:
        """The learned temperature of the stage-1 probabilities (``unary="temperature"`` CRFs only)."""
        if self.second != "crf" or self.unary != "temperature":
            return None
        scale = float(self.layout_.unpack(self.theta_)["scale"][0])
        return 1 / scale if scale else float("inf")
