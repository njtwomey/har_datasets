"""Zero-phase IIR filtering of continuous sessions."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np
from scipy.ndimage import median_filter as median_filter_nd
from scipy.signal import butter, sosfiltfilt
from scipy.signal import detrend as scipy_detrend

from har_datasets.core.dataset import HARDataset
from har_datasets.transforms._select import map_channels


def filter_signal(
    ds: HARDataset,
    cutoff: float | tuple[float, float],
    btype: str = "low",
    order: int = 4,
    modalities: Iterable[str] | None = None,
) -> HARDataset:
    """Zero-phase Butterworth filter (``low``, ``high``, ``band`` or ``bandstop``).

    Args:
        ds: Input dataset.
        cutoff: Cutoff in Hz, or ``(low, high)`` for band filters.
        btype: Filter type.
        order: Butterworth order.
        modalities: Only filter these modalities (all channels if None).

    Returns:
        The filtered dataset. Sessions too short to filter are left unchanged.
    """
    sos = butter(order, cutoff, btype=btype, fs=ds.fs, output="sos")
    padlen = 3 * (2 * len(sos) + 1)

    def fn(data: np.ndarray) -> np.ndarray:
        if data.shape[0] <= padlen:
            return data
        out: np.ndarray = sosfiltfilt(sos, data, axis=0)
        return out

    return map_channels(ds, modalities, fn)


def median_filter(ds: HARDataset, kernel: float = 0.1, modalities: Iterable[str] | None = None) -> HARDataset:
    """Running median (removes spikes while keeping edges).

    Args:
        ds: Input dataset.
        kernel: Kernel length in seconds (rounded to an odd number of samples, at least 3).
        modalities: Only filter these modalities (all channels if None).
    """
    size = max(3, round(kernel * ds.fs) // 2 * 2 + 1)

    def fn(data: np.ndarray) -> np.ndarray:
        out: np.ndarray = median_filter_nd(data, size=(size, 1), mode="nearest")
        return out

    return map_channels(ds, modalities, fn)


def detrend(
    ds: HARDataset, kind: Literal["constant", "linear"] = "linear", modalities: Iterable[str] | None = None
) -> HARDataset:
    """Remove the per-session mean (``constant``) or least-squares line (``linear``) from each channel."""

    def fn(data: np.ndarray) -> np.ndarray:
        out: np.ndarray = scipy_detrend(data, axis=0, type=kind)
        return out

    return map_channels(ds, modalities, fn)


def separate_gravity(ds: HARDataset, cutoff: float = 0.3, order: int = 3) -> HARDataset:
    """Split each accelerometer into ``acc_body`` (high-pass) and ``acc_grav`` (low-pass) channels.

    Follows the approach used for UCI-HAR (Anguita et al., 2013). Other channels are untouched.
    """
    sos = butter(order, cutoff, btype="low", fs=ds.fs, output="sos")
    padlen = 3 * (2 * len(sos) + 1)
    acc = [i for i, c in enumerate(ds.channels) if c.modality == "acc"]
    if not acc:
        raise ValueError("No accelerometer channels to separate")
    other = [i for i in range(len(ds.channels)) if i not in acc]
    body = [ds.channels[i].model_copy(update={"modality": "acc_body"}) for i in acc]
    grav = [ds.channels[i].model_copy(update={"modality": "acc_grav"}) for i in acc]

    def fn(data: np.ndarray) -> np.ndarray:
        a = data[:, acc].astype(np.float64)
        g = sosfiltfilt(sos, a, axis=0) if a.shape[0] > padlen else np.repeat(a.mean(0, keepdims=True), len(a), 0)
        return np.concatenate([data[:, other], a - g, g], axis=1)

    return ds.map_sessions(fn, channels=(*[ds.channels[i] for i in other], *body, *grav))
