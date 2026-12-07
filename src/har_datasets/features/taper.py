"""``Taper``: window functions as a pipeline step before feature extractors (or a model on raw windows)."""

from __future__ import annotations

from typing import Self

from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import Tags

from har_datasets.core.types import FloatArray
from har_datasets.features.base import check_windows
from har_datasets.transforms.taper import TaperName, taper


class Taper(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Multiply every window by a window function (Hann, Hamming, Blackman, Tukey, ...).

    See :mod:`har_datasets.transforms.taper` for why and which.

    Stateless, so ``make_pipeline(Taper("hann"), SomeFeatures(fs=50))`` is computed once for all windows and cached
    like the extractor alone. The spectral families (``SpectralFeatures``, ``CepstralFeatures``) have a ``taper``
    argument of their own; use that for them rather than tapering twice.

    Args:
        window: The window function: a :func:`scipy.signal.get_window` name, or ``(name, parameter)``.
        demean: Subtract each channel's mean before tapering.
        normalise: Keep the windows' power on average.

    Example:
        >>> import numpy as np
        >>> Taper("hann").fit_transform(np.ones((2, 3, 8))).shape
        (2, 3, 8)
    """

    def __init__(self, window: TaperName = "hann", *, demean: bool = False, normalise: bool = True) -> None:
        self.window = window
        self.demean = demean
        self.normalise = normalise

    def __sklearn_tags__(self) -> Tags:
        """Declare that 3D input is accepted and nothing is learned."""
        tags: Tags = super().__sklearn_tags__()
        tags.input_tags.three_d_array = True
        tags.requires_fit = False
        return tags

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Nothing to learn."""
        return self

    def transform(self, X: ArrayLike) -> FloatArray:
        """The tapered windows, ``(n, channels, time)``."""
        return taper(check_windows(X), self.window, demean=self.demean, normalise=self.normalise)


__all__ = ["Taper"]
