"""Tapers (window functions) for windows of signal: Hann, Hamming, Blackman, Tukey, ...

A window cut out of a longer recording starts and ends abruptly, and its Fourier transform smears the power of every
frequency into its neighbours (spectral leakage). Multiplying the window by a taper that falls towards zero at both
ends trades a little frequency resolution for much less leakage. The spectral feature families taper their windows
themselves (their ``taper`` argument); :func:`taper` does it to the windows, for anything else (in a pipeline:
:class:`har_datasets.features.Taper`).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import get_window

from har_datasets.core.types import FloatArray

#: a window function: a :func:`scipy.signal.get_window` name (``"hann"``, ``"hamming"``, ``"blackman"``, ``"boxcar"``,
#: ...), or a name with its parameter (``("tukey", 0.25)``, ``("kaiser", 8.0)``)
type TaperName = str | tuple[str, float]

#: other names for scipy's window functions
ALIASES: dict[str, str] = {"hanning": "hann", "rectangular": "boxcar", "none": "boxcar"}


def taper_weights(window: TaperName, n: int, *, normalise: bool = True) -> FloatArray:
    """The taper of ``n`` samples (periodic, as for spectral analysis).

    Args:
        window: The window function, see :data:`TaperName` (``"hanning"`` is ``"hann"``; ``"none"`` is ``"boxcar"``).
        n: Samples.
        normalise: Scale it to a mean square of 1, so a tapered window keeps the power of the original on average.

    Example:
        >>> w = taper_weights("hann", 8)
        >>> round(float(np.mean(w**2)), 6), float(w[0])
        (1.0, 0.0)
    """
    if isinstance(window, tuple):
        name: TaperName = (ALIASES.get(window[0], window[0]), window[1])
    else:
        name = ALIASES.get(window, window)
    w = np.asarray(get_window(name, n), dtype=np.float64)
    out: FloatArray = w / np.sqrt(np.mean(w**2)) if normalise else w
    return out


def taper(X: ArrayLike, window: TaperName = "hann", *, demean: bool = False, normalise: bool = True) -> FloatArray:
    """Multiply every window by a taper along time (the last axis).

    Args:
        X: Windows, ``(n, channels, time)`` (any array whose last axis is time).
        window: The window function, see :data:`TaperName`.
        demean: Subtract each channel's mean first, so a constant offset (gravity) is not turned into a bump that
            leaks into the low frequencies.
        normalise: Keep the power of the windows on average (see :func:`taper_weights`).

    Returns:
        The tapered windows (float64), shaped like ``X``.
    """
    arr = np.asarray(X, dtype=np.float64)
    if demean:
        arr = arr - arr.mean(axis=-1, keepdims=True)
    out: FloatArray = arr * taper_weights(window, arr.shape[-1], normalise=normalise)
    return out


__all__ = ["ALIASES", "TaperName", "taper", "taper_weights"]
