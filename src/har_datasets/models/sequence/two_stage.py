"""Two-stage sequence models: a probabilistic classifier per window, then a sequence model on its probabilities.

Reference:
    G. Hoefel and C. Elkan. Learning a two-stage SVM/CRF sequence classifier. CIKM, 2008.
"""

from __future__ import annotations

from typing import Literal, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import GroupKFold
from sklearn.utils.validation import check_is_fitted, validate_data

from har_datasets.core.types import FloatArray, IntArray
from har_datasets.models.routing import align_proba, routed_fit
from har_datasets.models.sequence import hmm
from har_datasets.models.sequence.chain import as_matrix, chains_of, check_labels, decode, transitions_frame
from har_datasets.models.sequence.crf import Unary, _Layout, train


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
      likelihoods, with transition probabilities and the probability of the first label of a chain (the class
      priors) counted from the training labels. A baseline showing what plain temporal smoothing gives; a chain of
      one window gets the stage-1 probabilities back.

    Args:
        base: Stage-1 classifier (cloned; it receives ``groups=`` too wherever it uses them: its own ``fit``, a
            search's inner cross-validation, a pipeline step, see :mod:`~har_datasets.models.routing`).
        second: ``"crf"`` or ``"hmm"``.
        unary: How the CRF uses the log-probabilities: ``"temperature"`` or ``"linear"``.
        use_features: Also give the CRF the (standardised) input features.
        inner_splits: Subject-wise inner folds for the held-out stage-1 probabilities.
        C: Inverse L2 penalty of the CRF.
        max_iter: L-BFGS iterations of the CRF.
        chunk: Training chains are cut into pieces of at most this many windows.
        decode: ``"viterbi"`` (the most likely sequence) or ``"marginal"`` (each window's most likely label).
        floor: Probabilities are clipped to at least this before taking logs.

    Attributes:
        classes_: The classes, in the type of the training labels (predictions keep it).
        n_features_in_: Number of features (or channels of windows) seen in ``fit`` (checked when predicting).
        n_iter_: L-BFGS iterations of the CRF (0 for the HMM, which only counts).
        stage1_: Stage 1, refitted on all training windows.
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

    def _fit_base(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None) -> object:
        est = clone(self.base)
        if not hasattr(est, "predict_proba"):
            raise ValueError(f"Stage 1 ({type(est).__name__}) must have predict_proba")
        return routed_fit(est, X, y, groups=groups)

    def _proba(self, est: object, X: np.ndarray) -> FloatArray:
        """Stage-1 probabilities aligned with ``classes_`` (classes stage 1 never saw get 0)."""
        raw = np.asarray(est.predict_proba(X), dtype=np.float64)  # type: ignore[attr-defined]
        return align_proba(raw, list(est.classes_), list(self.classes_))  # type: ignore[attr-defined]

    def _check_input(self, X: ArrayLike, *, reset: bool) -> np.ndarray:
        """``X`` as an array (stage 1 validates its contents); records or checks the number of columns / channels."""
        if issparse(X):
            raise TypeError(f"{type(self).__name__} does not support sparse input: pass a dense array")
        arr = np.asarray(X)
        if arr.ndim < 2:
            raise ValueError(
                "Expected 2D array, got 1D array instead. Reshape your data either using array.reshape(-1, 1) if it "
                "has a single feature or array.reshape(1, -1) if it is a single sample."
            )
        validate_data(self, arr, reset=reset, skip_check_array=True)
        return arr

    def stage1_proba(self, X: ArrayLike) -> FloatArray:
        """Stage-1 probabilities (before the sequence model) of every window."""
        check_is_fitted(self)
        return self._proba(self.stage1_, self._check_input(X, reset=False))

    # -- stage 2 inputs

    def _inputs(self, P: FloatArray, X: np.ndarray) -> FloatArray:
        L = np.log(np.clip(P, self.floor, 1.0))
        if not self.use_features:
            return L
        F = (as_matrix(X, "use_features=True") - self.mean_) / self.scale_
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
            ValueError: Without ``sequences``, for continuous (regression) targets, or with fewer than two subjects
                (recordings) to hold out.
        """
        Xa = self._check_input(X, reset=True)
        ya = check_labels(y, len(Xa))
        if len(ya) < 2:
            raise ValueError(f"{type(self).__name__} needs at least 2 samples, got {len(ya)} sample")
        g = None if groups is None else np.asarray(groups)
        parts = chains_of(sequences, len(ya), type(self).__name__)
        self.classes_, codes = np.unique(ya, return_inverse=True)
        K = len(self.classes_)
        if self.second == "hmm":
            self.stage1_ = self._fit_base(Xa, ya, g)
            self.log_transitions_, self.log_prior_ = hmm.count(codes, parts, K)
            self.n_iter_ = 0  # nothing to optimise: the HMM only counts
            return self
        if self.use_features:
            F = as_matrix(Xa, "use_features=True")
            self.mean_ = F.mean(0)
            self.scale_ = np.where(F.std(0) > 0, F.std(0), 1.0)
        split_on = g if g is not None else np.asarray(sequences, dtype=np.float64)[:, 0]
        n_splits = min(self.inner_splits, len(np.unique(split_on)))
        if n_splits < 2:
            raise ValueError(
                "TwoStageClassifier needs at least two subjects (or recordings) for held-out stage-1 outputs"
            )
        held_out = np.zeros((len(ya), K))
        for fit_rows, out_rows in GroupKFold(n_splits=n_splits).split(Xa, ya, split_on):
            est = self._fit_base(Xa[fit_rows], ya[fit_rows], None if g is None else g[fit_rows])
            held_out[out_rows] = self._proba(est, Xa[out_rows])
        n_features = Xa.shape[1] if self.use_features else 0
        self.layout_ = _Layout(K, K, n_features, self.unary)
        U = self._inputs(held_out, Xa)
        self.theta_, self.n_iter_ = train(U, codes, parts, self.layout_, self.C, self.max_iter, self.chunk)
        self.stage1_ = self._fit_base(Xa, ya, g)
        return self

    def _scores(self, X: ArrayLike, sequences: ArrayLike | None) -> tuple[FloatArray, FloatArray, list[IntArray]]:
        check_is_fitted(self)
        Xa = self._check_input(X, reset=False)
        parts = chains_of(sequences, len(Xa), type(self).__name__)
        P = self._proba(self.stage1_, Xa)
        if self.second == "hmm":
            return hmm.emissions(P, self.log_prior_, parts, self.floor), self.log_transitions_, parts
        p = self.layout_.unpack(self.theta_)
        return self.layout_.emissions(p, self._inputs(P, Xa)), p["A"], parts

    def predict_proba(self, X: ArrayLike, sequences: ArrayLike | None = None) -> FloatArray:
        """Marginal probability of every class for every window, given its whole chain."""
        E, A, parts = self._scores(X, sequences)
        proba, _ = decode(E, A, parts, path=False)
        return np.asarray(proba, dtype=np.float64)

    def predict(self, X: ArrayLike, sequences: ArrayLike | None = None) -> np.ndarray:
        """Labels: the most likely sequence of every chain (``decode="viterbi"``) or each window's most likely one."""
        return self.predict_with_proba(X, sequences, proba=False)[0]

    def predict_with_proba(
        self, X: ArrayLike, sequences: ArrayLike | None = None, *, proba: bool = True
    ) -> tuple[np.ndarray, FloatArray]:
        """``(predict(X), predict_proba(X))`` from one pass of stage 1 and one computation of the scores.

        Args:
            X: Inputs of stage 1.
            sequences: :attr:`Windows.sequences` of these windows.
            proba: Compute the probabilities (an empty array without: :meth:`predict` only needs the labels).
        """
        E, A, parts = self._scores(X, sequences)
        marginal = self.decode == "marginal"
        P, codes = decode(E, A, parts, marginals=proba or marginal, path=not marginal)
        if marginal:
            codes = np.asarray(P).argmax(1)
        labels: np.ndarray = self.classes_[np.asarray(codes, dtype=np.intp)]
        return labels, np.asarray(P if P is not None else np.empty((len(E), 0)), dtype=np.float64)

    @property
    def transitions_(self) -> pd.DataFrame:
        """Transition scores (CRF) or log-probabilities (HMM): rows are the previous label, columns the next."""
        check_is_fitted(self)
        A = self.log_transitions_ if self.second == "hmm" else self.layout_.unpack(self.theta_)["A"]
        return transitions_frame(A, self.classes_)

    @property
    def temperature_(self) -> float | None:
        """The learned temperature of the stage-1 probabilities (``unary="temperature"`` CRFs only)."""
        check_is_fitted(self)
        if self.second != "crf" or self.unary != "temperature":
            return None
        scale = float(self.layout_.unpack(self.theta_)["scale"][0])
        return 1 / scale if scale else float("inf")
