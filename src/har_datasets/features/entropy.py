"""Entropy and regularity: how well a signal's recent past predicts it, as in heart-rate and EEG analysis.

* sample entropy (Richman & Moorman, 2000) and approximate entropy (Pincus, 1991): how often templates of
  ``dimension`` samples that match (within ``tolerance`` standard deviations) still match one sample later;
* fuzzy entropy (Chen et al., 2007): the same with a smooth similarity, each template less its own mean;
* multiscale entropy (Costa et al., 2002): sample entropy of the window averaged over blocks of each scale (with the
  tolerance of the original window), averaged over the scales: the complexity index, per scale;
* dispersion entropy (Rostaghi & Azami, 2016): the entropy of the patterns of amplitude classes;
* SVD entropy: how evenly the delay embedding spreads over its principal directions;
* statistical complexity (Rosso et al., 2007): permutation entropy times the distance of the ordinal patterns from
  uniform; it is low for both regular and random signals and high for structured ones.

Every measure is of the standardised window (less its mean, over its standard deviation), so none depends on the
signal's offset or scale. Low values mean regular, predictable signals.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from har_datasets.core.types import FloatArray
from har_datasets.features._dynamics import distribution, embed, pairwise_batch, standardised
from har_datasets.features.base import PerChannelFeatures
from har_datasets.features.complexity import ordinal_distribution, shannon

_EPS = 1e-12

#: every measure of :class:`EntropyFeatures`, in its default order
ENTROPY_FEATURES: tuple[str, ...] = (
    "sample_entropy",
    "approximate_entropy",
    "fuzzy_entropy",
    "multiscale_entropy",
    "dispersion_entropy",
    "svd_entropy",
    "statistical_complexity",
)


def _distances(Z: FloatArray) -> FloatArray:
    """Absolute differences between every pair of samples: ``(S, T)`` to ``(S, T, T)``."""
    out: FloatArray = np.abs(Z[:, :, None] - Z[:, None, :])
    return out


def _chebyshev(D0: FloatArray, dimension: int, length: int) -> FloatArray:
    """Chebyshev distances between the first ``length`` templates of ``dimension`` samples, from sample distances."""
    D = D0[:, :length, :length].copy()
    for k in range(1, dimension):
        np.maximum(D, D0[:, k : k + length, k : k + length], out=D)
    return D


def _sample_entropy(Z: FloatArray, dimension: int, tolerance: float, D0: FloatArray | None = None) -> FloatArray:
    """Sample entropy of each row of ``Z`` (already in the units ``tolerance`` is in)."""
    length = Z.shape[-1] - dimension
    if length < 2:
        return np.zeros(len(Z))
    D0 = _distances(Z) if D0 is None else D0
    dist = _chebyshev(D0, dimension, length)
    matches = (dist <= tolerance).sum(axis=(1, 2)) - length  # ordered pairs, without self-matches
    np.maximum(dist, D0[:, dimension : dimension + length, dimension : dimension + length], out=dist)
    longer = (dist <= tolerance).sum(axis=(1, 2)) - length
    bound = math.log(length * (length - 1) / 2)  # the largest value it can take: one match among every pair
    out: FloatArray = np.where(longer > 0, np.log(np.maximum(matches, 1) / np.maximum(longer, 1)), bound)
    return out


def sample_entropy(X: FloatArray, dimension: int = 2, tolerance: float = 0.2) -> FloatArray:
    """Sample entropy (Richman & Moorman, 2000) of the standardised series along the last axis.

    The negative log of the chance that two templates of ``dimension`` samples within ``tolerance`` standard
    deviations (Chebyshev distance) still match with one more sample; a template is not compared with itself. With no
    match of ``dimension + 1`` samples it is undefined, and reported as the largest value it can take (the log of the
    number of pairs of templates).

    Example:
        >>> t = np.arange(200)
        >>> noise = np.random.default_rng(0).standard_normal(200)
        >>> bool(sample_entropy(np.sin(t / 5)) < 0.3 < 2 < sample_entropy(noise))
        True
    """
    Z = standardised(np.asarray(X, dtype=np.float64))
    return _sample_entropy(Z.reshape(-1, Z.shape[-1]), dimension, tolerance).reshape(Z.shape[:-1])


def _approximate_entropy(D0: FloatArray, dimension: int, tolerance: float) -> FloatArray:
    """Approximate entropy from the sample distances of standardised rows."""
    n = D0.shape[-1]
    phi = []
    for m in (dimension, dimension + 1):
        length = n - m + 1
        share = (_chebyshev(D0, m, length) <= tolerance).sum(axis=2) / length  # with the self-match: never zero
        phi.append(np.log(share).mean(axis=1))
    out: FloatArray = phi[0] - phi[1]
    return out


def _fuzzy_entropy(Z: FloatArray, dimension: int, tolerance: float, power: float = 2.0) -> FloatArray:
    """Fuzzy entropy (Chen et al., 2007): templates less their means, similarity ``exp(-d ** power / tolerance)``."""
    signed = Z[:, :, None] - Z[:, None, :]
    length = Z.shape[-1] - dimension
    phi = []
    for m in (dimension, dimension + 1):
        views = [signed[:, k : k + length, k : k + length] for k in range(m)]
        mean = sum(views[1:], views[0].copy()) / m  # the difference of the two templates' means
        d = np.abs(views[0] - mean)
        for v in views[1:]:
            np.maximum(d, np.abs(v - mean), out=d)
        similarity = np.exp(-(d**power) / tolerance)
        phi.append((similarity.sum(axis=(1, 2)) - length) / (length * (length - 1)))
    out: FloatArray = np.log(phi[0]) - np.log(phi[1])
    return out


def _multiscale_entropy(Z: FloatArray, dimension: int, tolerance: float, scales: Sequence[int]) -> FloatArray:
    """Sample entropy of block means at each scale, averaged over the scales (the tolerance stays the window's)."""
    values = []
    for s in scales:
        n = Z.shape[-1] // s
        coarse = Z[:, : n * s].reshape(len(Z), n, s).mean(axis=2)
        values.append(_sample_entropy(coarse, dimension, tolerance))
    out: FloatArray = np.mean(values, axis=0)
    return out


def dispersion_entropy(X: FloatArray, dimension: int = 2, classes: int = 6) -> FloatArray:
    """Normalised dispersion entropy (Rostaghi & Azami, 2016) along the last axis.

    Each sample is put in one of ``classes`` amplitude classes through the normal distribution with the series' mean
    and standard deviation; the entropy is that of the patterns of ``dimension`` successive classes, over its
    largest value. In ``[0, 1]``.
    """
    Z = standardised(np.asarray(X, dtype=np.float64))
    symbols = np.clip(np.round(classes * ndtr(Z) + 0.5), 1, classes).astype(np.intp) - 1
    codes = (embed(symbols, dimension) * classes ** np.arange(dimension)).sum(axis=-1)
    n_patterns = classes**dimension
    out: FloatArray = shannon(distribution(codes, n_patterns)) / math.log(n_patterns)
    return out


def svd_entropy(X: FloatArray, order: int = 3, delay: int = 1) -> FloatArray:
    """Normalised SVD entropy along the last axis, in ``[0, 1]``.

    The entropy of the singular values (as shares of their sum) of the standardised series' delay embedding, over its
    largest value.
    """
    E = embed(standardised(np.asarray(X, dtype=np.float64)), order, delay)
    singular = np.sqrt(np.clip(np.linalg.eigvalsh(np.einsum("...ti,...tj->...ij", E, E)), 0.0, None))
    total = singular.sum(axis=-1, keepdims=True)
    shares = np.where(total > _EPS, singular / np.where(total > _EPS, total, 1.0), 0.0)
    out: FloatArray = shannon(shares) / math.log(order)
    return out


def statistical_complexity(X: FloatArray, order: int = 3, delay: int = 1) -> FloatArray:
    """Jensen-Shannon statistical complexity (Rosso et al., 2007) of the ordinal patterns along the last axis.

    The normalised permutation entropy times the Jensen-Shannon divergence of the patterns' distribution from the
    uniform one (normalised by its largest value): zero for a monotone signal and for white noise alike.
    """
    p = ordinal_distribution(np.asarray(X, dtype=np.float64), order, delay)
    n = p.shape[-1]
    entropy = shannon(p)
    divergence = shannon((p + 1.0 / n) / 2) - entropy / 2 - math.log(n) / 2
    largest = -0.5 * ((n + 1) / n * math.log(n + 1) - 2 * math.log(2 * n) + math.log(n))
    out: FloatArray = divergence / largest * entropy / math.log(n)
    return out


class EntropyFeatures(PerChannelFeatures):
    """Per-channel entropies and statistical complexity, as in heart-rate and EEG analysis.

    Sample, approximate, fuzzy and multiscale entropy compare every pair of templates in a window, so they cost
    ``T^2`` per window and channel (a few milliseconds for 128 samples); the others are linear in ``T``.

    Args:
        features: Names from :data:`ENTROPY_FEATURES`; all by default.
        dimension: Template length (samples) of sample, approximate, fuzzy, multiscale and dispersion entropy.
        tolerance: How close two templates must be to match, in standard deviations of the window (the usual 0.2).
        scales: Block lengths (samples) multiscale entropy averages over.
        order: Embedding dimension of SVD entropy and statistical complexity.
        classes: Number of amplitude classes of dispersion entropy.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.

    Example:
        >>> x = np.random.default_rng(0).standard_normal((2, 1, 128))
        >>> EntropyFeatures(features=["sample_entropy", "svd_entropy"]).fit_transform(x).shape
        (2, 2)
    """

    def __init__(
        self,
        features: Sequence[str] | None = None,
        dimension: int = 2,
        tolerance: float = 0.2,
        scales: Sequence[int] = (1, 2, 3, 4),
        order: int = 3,
        classes: int = 6,
        channel_names: Sequence[str] | None = None,
    ) -> None:
        self.features = features
        self.dimension = dimension
        self.tolerance = tolerance
        self.scales = scales
        self.order = order
        self.classes = classes
        self.channel_names = channel_names

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Record the input shape and check that the windows are long enough for the selected measures.

        Raises:
            ValueError: If a parameter is out of range, or a window is too short for a selected measure.
        """
        super().fit(X, y)
        selected = self._selected()
        if self.dimension < 1 or self.order < 2 or self.classes < 2 or not self.tolerance > 0:
            raise ValueError("EntropyFeatures needs dimension >= 1, order >= 2, classes >= 2 and tolerance > 0")
        if not self.scales or min(self.scales) < 1:
            raise ValueError(f"scales must be positive block lengths, got {self.scales}")
        needed = self.dimension + 3  # three templates (so at least two pairs) of dimension + 1 samples
        if "multiscale_entropy" in selected:
            needed = max(needed, max(self.scales) * needed)
        if self.n_timesteps_ < needed:
            raise ValueError(f"EntropyFeatures needs windows of at least {needed} samples, got {self.n_timesteps_}")
        return self

    def _selected(self) -> list[str]:
        names = list(self.features) if self.features is not None else list(ENTROPY_FEATURES)
        unknown = sorted(set(names) - set(ENTROPY_FEATURES))
        if unknown:
            raise ValueError(f"Unknown entropy features {unknown}; available: {list(ENTROPY_FEATURES)}")
        return names

    def _chunk_windows(self, n_channels: int, n_timesteps: int) -> int:
        return min(super()._chunk_windows(n_channels, n_timesteps), pairwise_batch(n_channels, n_timesteps))

    def _per_channel(self, X: FloatArray) -> FloatArray:
        n, c, t = X.shape
        Z = standardised(X).reshape(n * c, t)
        selected = self._selected()
        D0 = _distances(Z) if {"sample_entropy", "approximate_entropy"} & set(selected) else None
        columns: list[FloatArray] = []
        for name in selected:
            match name:
                case "sample_entropy":
                    columns.append(_sample_entropy(Z, self.dimension, self.tolerance, D0))
                case "approximate_entropy":
                    assert D0 is not None
                    columns.append(_approximate_entropy(D0, self.dimension, self.tolerance))
                case "fuzzy_entropy":
                    columns.append(_fuzzy_entropy(Z, self.dimension, self.tolerance))
                case "multiscale_entropy":
                    columns.append(_multiscale_entropy(Z, self.dimension, self.tolerance, self.scales))
                case "dispersion_entropy":
                    columns.append(dispersion_entropy(Z, self.dimension, self.classes))
                case "svd_entropy":
                    columns.append(svd_entropy(Z, self.order))
                case _:
                    columns.append(statistical_complexity(Z, self.order))
        return np.stack(columns, axis=1).reshape(n, c, -1)

    def _statistic_names(self) -> list[str]:
        return self._selected()
