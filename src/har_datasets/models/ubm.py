"""Register every class to a universal background model by one MAP step, and classify windows against each.

See :mod:`har_datasets.features.learned.ubm` for the universal background model (UBM) and the statistics this
classifier takes.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from har_datasets.core.types import FloatArray

#: the smallest component weight (a component no training frame visits would otherwise weigh nothing)
_TINY = 1e-12


class MAPClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Register every class to the UBM by one MAP step, then score windows by their likelihood under each class.

    The input is each window's Baum-Welch statistics against the UBM (the output of
    ``UBMFeatures(output="statistics")``): per component *k*, the occupancy ``N_k`` and the first-order statistic
    ``F_k``, in the component's whitened coordinates (its standard deviations, for diagonal covariances; any
    covariance type works).

    **Registration** (fitting) is the relevance-MAP step of speaker verification (Reynolds, Quatieri & Dunn, 2000):
    one EM step from the UBM, with the UBM as the prior. The statistics of all of a class's training windows are
    summed (``N_ck``, ``F_ck``), and every component moves towards the class by ``α_ck = N_ck / (N_ck + r)``: nearly
    all the way if it explains much of the class (α near 1), not at all if the class never visits it (α near 0).

    * Its **mean** moves by ``δ_ck = F_ck / (N_ck + r)`` (whitened), towards the class's own mean of the frames the
      component explains.
    * Its **weight** becomes ``α_ck N_ck / T_c + (1 − α_ck) w_k`` (renormalised; ``T_c`` is the class's frames and
      ``w_k`` the component's share of all training frames), so a class's model favours the components it uses.
      Where the UBM's components each sit on one class, this is what tells the classes apart: their means then have
      nowhere to move. ``adapt_weights=False`` moves the means only, as speaker verification usually does.

    Covariances stay the UBM's.

    **Scoring**: a window's score for class *c* is ``Σ_k N_k log(ŵ_ck / w_k) + Σ_k F_k·δ_ck − ½ Σ_k N_k |δ_ck|²``, its
    frames' expected log-likelihood ratio between the class's model and the reference model, under the UBM's
    posteriors. It is a lower bound of the exact log-likelihood ratio (Jensen's inequality, the bound EM maximises),
    close when the class moves the components little: "linear scoring" in speaker recognition. Probabilities are the
    softmax of the scores.

    Args:
        n_components: Components of the UBM that made the statistics.
        relevance: The relevance factor *r*: a component moves halfway to the class's mean after ``r`` frames' worth of
            the class's data.
        adapt_weights: Adapt the components' weights as well as their means.
        priors: Add the log class frequencies to the scores (False: every class equally likely beforehand, suited
            to macro-averaged scores).

    Attributes:
        offsets_: ``(n_classes, K, dims)``, the registered means relative to the UBM's (``δ_ck``), in standard
            deviations.
        occupancy_: ``(n_classes, K)``, ``N_ck``: how much of each class's data each component explains.
        adaptation_: ``(n_classes, K)``, ``α_ck``: how far each component moved towards each class (0 to 1).
        weights_: ``(n_classes, K)``, each class's component weights (the reference weights without
            ``adapt_weights``).
        reference_weights_: ``(K,)``, each component's share of all training frames.
    """

    def __init__(
        self, n_components: int = 16, relevance: float = 16.0, adapt_weights: bool = True, priors: bool = False
    ) -> None:
        self.n_components = n_components
        self.relevance = relevance
        self.adapt_weights = adapt_weights
        self.priors = priors

    def _split(self, S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(N, F)`` from the statistics' columns.

        Raises:
            ValueError: If the columns are not ``K + K·dims`` for ``K = n_components``.
        """
        k = self.n_components
        dims, rest = divmod(S.shape[1] - k, k)
        if rest or dims < 1:
            raise ValueError(
                f"{S.shape[1]} columns are not the statistics of a {k}-component UBM (K + K·dims columns): pass "
                "UBMFeatures(output='statistics') with the same n_components"
            )
        return S[:, :k], S[:, k:].reshape(len(S), k, dims)

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Register every class: sum its windows' statistics and take one MAP step from the UBM.

        Raises:
            ValueError: For statistics of another number of components, or continuous targets.
        """
        S, labels = validate_data(self, X, y)
        check_classification_targets(labels)
        N, F = self._split(np.asarray(S, dtype=np.float64))
        self.classes_, codes = np.unique(labels, return_inverse=True)
        n_classes = len(self.classes_)
        self.occupancy_ = np.stack([N[codes == c].sum(axis=0) for c in range(n_classes)])
        first = np.stack([F[codes == c].sum(axis=0) for c in range(n_classes)])
        self.offsets_ = first / (self.occupancy_ + self.relevance)[..., None]
        self.adaptation_ = self.occupancy_ / (self.occupancy_ + self.relevance)
        total = self.occupancy_.sum(axis=0)
        self.reference_weights_ = np.maximum(total / total.sum(), _TINY)
        if self.adapt_weights:
            used = self.occupancy_ / self.occupancy_.sum(axis=1, keepdims=True)
            w = self.adaptation_ * used + (1 - self.adaptation_) * self.reference_weights_
            self.weights_ = np.maximum(w / w.sum(axis=1, keepdims=True), _TINY)
        else:
            self.weights_ = np.tile(self.reference_weights_, (n_classes, 1))
        self.log_prior_ = np.log(np.bincount(codes, minlength=n_classes) / len(codes))
        return self

    def scores(self, X: ArrayLike) -> FloatArray:
        """Every window's score for every class (the expected log-likelihood ratio against the UBM, see above)."""
        check_is_fitted(self)
        S = validate_data(self, X, reset=False)
        N, F = self._split(np.asarray(S, dtype=np.float64))
        log_ratio = np.log(self.weights_) - np.log(self.reference_weights_)
        means = np.einsum("nkd,ckd->nc", F, self.offsets_) - 0.5 * N @ (self.offsets_**2).sum(axis=2).T
        out: FloatArray = N @ log_ratio.T + means
        return out + self.log_prior_ if self.priors else out

    def decision_function(self, X: ArrayLike) -> FloatArray:
        """The scores, ``(n, n_classes)``; for two classes, the second's score less the first's."""
        s = self.scores(X)
        out: FloatArray = s[:, 1] - s[:, 0] if len(self.classes_) == 2 else s
        return out

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """The softmax of the scores, columns ordered as ``classes_``."""
        out: FloatArray = softmax(self.scores(X), axis=1)
        return out

    def predict(self, X: ArrayLike) -> np.ndarray:
        """The class with the highest score."""
        scores = self.scores(X)
        labels: np.ndarray = self.classes_[np.argmax(scores, axis=1)]
        return labels


__all__ = ["MAPClassifier"]
