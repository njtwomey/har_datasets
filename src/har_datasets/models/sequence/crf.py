"""Linear-chain conditional random fields: the model, its training and :class:`LinearChainCRF`.

The CRF is trained by maximum likelihood (L-BFGS, an L2 penalty of strength ``1 / C``), with exact
forward-backward inference on the training chains, cut into pieces of at most ``chunk`` windows (transitions are
local, and short pieces train much faster) and packed time-major without padding (see :class:`.chain.Packed`).
``predict`` returns the most likely sequence of labels (Viterbi) and ``predict_proba`` each window's marginal
probabilities; chains are never cut for prediction.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from har_datasets.core.types import FloatArray, IntArray
from har_datasets.logging import logger
from har_datasets.models.sequence.chain import (
    Packed,
    chains_of,
    check_labels,
    decode,
    forward_backward,
    pieces,
    transitions_frame,
)

type Unary = Literal["temperature", "linear"]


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


def objective(
    U: FloatArray, codes: IntArray, parts: Sequence[IntArray], layout: _Layout, C: float, chunk: int
) -> Callable[[FloatArray], tuple[float, FloatArray]]:
    """The penalised negative log-likelihood per window, and its gradient, as a function of the parameters.

    Args:
        U: Inputs of every window (log-probabilities and / or features, as ``layout`` says).
        codes: Every window's class code.
        parts: The training chains, cut into pieces of at most ``chunk`` windows.
        layout: How inputs become scores.
        C: Inverse L2 penalty.
        chunk: Longest piece.
    """
    packed = Packed.of(pieces(parts, chunk))
    Up = U[packed.rows]  # every array in the packed order, once: no gathers per evaluation
    Y = codes[packed.rows]
    n, K = len(Y), layout.n_classes
    onehot = np.zeros((n, K))
    onehot[np.arange(n), Y] = 1.0
    counts = np.zeros((K, K))
    np.add.at(counts, (Y[packed.previous], Y[packed.offsets[1] :]), 1.0)

    def f(theta: FloatArray) -> tuple[float, FloatArray]:
        p = layout.unpack(theta)
        E = layout.emissions(p, Up)
        log_z, marginals, pairs = forward_backward(E, p["A"], packed)
        nll = float(log_z.sum() - (E * onehot).sum() - (p["A"] * counts).sum())
        reg, reg_grad = layout.penalty(p)
        grads = layout.gradient(p, Up, marginals - onehot, pairs - counts)
        total = {k: grads[k] + reg_grad[k] / C for k in grads}
        return (nll + reg / C) / n, layout.pack(total) / n

    return f


def train(
    U: FloatArray, codes: IntArray, parts: Sequence[IntArray], layout: _Layout, C: float, max_iter: int, chunk: int
) -> tuple[FloatArray, int]:
    """Maximum-likelihood CRF parameters (L-BFGS) on chains of inputs ``U`` with label codes ``codes``.

    Returns:
        The parameters and the number of iterations taken.
    """
    f = objective(U, codes, parts, layout, C, chunk)
    result = minimize(f, layout.initial(), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    if not result.success:
        logger.debug("CRF optimisation stopped: {}", result.message)
    theta: FloatArray = result.x
    return theta, int(result.nit)


class LinearChainCRF(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """A linear-chain conditional random field on window features.

    Emission scores are a linear function of the (standardised) features, plus a learned score for every
    transition between consecutive windows' labels.

    Args:
        C: Inverse L2 penalty (larger: weaker penalty), as in scikit-learn's ``LogisticRegression``.
        max_iter: L-BFGS iterations.
        chunk: Training chains are cut into pieces of at most this many windows.

    Attributes:
        classes_: The classes, in the type of the training labels (predictions keep it).
        n_features_in_: Number of features seen in ``fit`` (checked when predicting).
        n_iter_: L-BFGS iterations taken.
        transitions_: Learned transition scores.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 200, chunk: int = 128) -> None:
        self.C = C
        self.max_iter = max_iter
        self.chunk = chunk

    def _check_input(self, X: ArrayLike, *, reset: bool) -> FloatArray:
        Xa: FloatArray = validate_data(self, X, reset=reset, dtype=np.float64)
        return Xa

    def _inputs(self, X: ArrayLike) -> FloatArray:
        check_is_fitted(self)
        U: FloatArray = (self._check_input(X, reset=False) - self.mean_) / self.scale_
        return U

    def fit(self, X: ArrayLike, y: ArrayLike, sequences: ArrayLike | None = None) -> Self:
        """Fit on windows in time order.

        Args:
            X: Features ``(n_windows, n_features)``.
            y: Labels (any type; ``classes_`` and predictions keep it).
            sequences: :attr:`Windows.sequences` of these windows.

        Returns:
            self

        Raises:
            ValueError: Without ``sequences``, for inputs that are not a finite feature matrix, or for continuous
                (regression) targets.
        """
        Xa = self._check_input(X, reset=True)
        ya = check_labels(y, len(Xa))
        parts = chains_of(sequences, len(Xa), type(self).__name__)
        self.classes_, codes = np.unique(ya, return_inverse=True)
        self.mean_ = Xa.mean(0)
        self.scale_ = np.where(Xa.std(0) > 0, Xa.std(0), 1.0)
        self.layout_ = _Layout(len(self.classes_), 0, Xa.shape[1])
        U = self._inputs(Xa)
        self.theta_, self.n_iter_ = train(U, codes, parts, self.layout_, self.C, self.max_iter, self.chunk)
        return self

    def _scores(self, X: ArrayLike, sequences: ArrayLike | None) -> tuple[FloatArray, FloatArray, list[IntArray]]:
        U = self._inputs(X)
        p = self.layout_.unpack(self.theta_)
        return self.layout_.emissions(p, U), p["A"], chains_of(sequences, len(U), type(self).__name__)

    def predict_proba(self, X: ArrayLike, sequences: ArrayLike | None = None) -> FloatArray:
        """Marginal probability of every class for every window, given its whole chain."""
        E, A, parts = self._scores(X, sequences)
        proba, _ = decode(E, A, parts, path=False)
        return np.asarray(proba, dtype=np.float64)

    def predict(self, X: ArrayLike, sequences: ArrayLike | None = None) -> np.ndarray:
        """The most likely sequence of labels of every chain (Viterbi)."""
        E, A, parts = self._scores(X, sequences)
        _, codes = decode(E, A, parts, marginals=False)
        out: np.ndarray = self.classes_[np.asarray(codes, dtype=np.intp)]
        return out

    def predict_with_proba(self, X: ArrayLike, sequences: ArrayLike | None = None) -> tuple[np.ndarray, FloatArray]:
        """``(predict(X), predict_proba(X))`` from one computation of the scores."""
        E, A, parts = self._scores(X, sequences)
        proba, codes = decode(E, A, parts)
        return self.classes_[np.asarray(codes, dtype=np.intp)], np.asarray(proba, dtype=np.float64)

    @property
    def transitions_(self) -> pd.DataFrame:
        """Learned transition scores (rows: previous label, columns: next)."""
        check_is_fitted(self)
        return transitions_frame(self.layout_.unpack(self.theta_)["A"], self.classes_)
