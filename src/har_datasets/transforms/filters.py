"""Zero-phase IIR filtering of continuous sessions."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np
from scipy.ndimage import median_filter as median_filter_nd
from scipy.signal import butter, sosfiltfilt
from scipy.signal import detrend as scipy_detrend

from har_datasets.core.dataset import HARDataset
from har_datasets.core.info import ChannelSpec
from har_datasets.core.types import FloatArray
from har_datasets.transforms._select import channel_indices, map_channels, require_finite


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
        modalities: Only filter these modalities (all but binary channels if None).

    Returns:
        The filtered dataset. Sessions too short to filter are left unchanged.

    Raises:
        ValueError: If a filtered channel has non-finite values: fill them first with
            :func:`~har_datasets.transforms.interpolate_missing`.
    """
    require_finite(ds, channel_indices(ds, modalities), "filter_signal")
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
        modalities: Only filter these modalities (all but binary channels if None).

    Raises:
        ValueError: If a filtered channel has non-finite values: fill them first with
            :func:`~har_datasets.transforms.interpolate_missing`.
    """
    require_finite(ds, channel_indices(ds, modalities), "median_filter")
    size = max(3, round(kernel * ds.fs) // 2 * 2 + 1)

    def fn(data: np.ndarray) -> np.ndarray:
        out: np.ndarray = median_filter_nd(data, size=(size, 1), mode="nearest")
        return out

    return map_channels(ds, modalities, fn)


def detrend(
    ds: HARDataset, kind: Literal["constant", "linear"] = "linear", modalities: Iterable[str] | None = None
) -> HARDataset:
    """Remove the per-session mean (``constant``) or least-squares line (``linear``) from each channel.

    Raises:
        ValueError: If a detrended channel has non-finite values: fill them first with
            :func:`~har_datasets.transforms.interpolate_missing`.
    """
    require_finite(ds, channel_indices(ds, modalities), "detrend")

    def fn(data: np.ndarray) -> np.ndarray:
        out: np.ndarray = scipy_detrend(data, axis=0, type=kind)
        return out

    return map_channels(ds, modalities, fn)


def estimate_gravity(acc: np.ndarray, fs: float, cutoff: float = 0.3, order: int = 3) -> FloatArray:
    """The gravity part of accelerometer samples ``(n, axes)``: a zero-phase Butterworth low-pass.

    A session too short to filter gets its mean instead. Used by :func:`separate_gravity`,
    :func:`~har_datasets.transforms.orientation.vertical_horizontal` and
    :func:`~har_datasets.transforms.orientation.add_tilt`.

    Args:
        acc: Accelerometer samples (rows), finite.
        fs: Sampling rate in Hz.
        cutoff: Low-pass cutoff in Hz.
        order: Butterworth order.
    """
    sos = butter(order, cutoff, btype="low", fs=fs, output="sos")
    a = np.asarray(acc, dtype=np.float64)
    if len(a) <= 3 * (2 * len(sos) + 1):  # sosfiltfilt's default padding needs more samples
        return np.repeat(a.mean(axis=0, keepdims=True), len(a), axis=0)
    out: FloatArray = sosfiltfilt(sos, a, axis=0)
    return out


def separate_gravity(
    ds: HARDataset, cutoff: float = 0.3, order: int = 3, *, body: str = "acc_body", gravity: str = "acc_grav"
) -> HARDataset:
    """Split each accelerometer into body (high-pass) and gravity (low-pass) channels.

    Follows the approach used for UCI-HAR (Anguita et al., 2013). Other channels are untouched.

    Args:
        ds: Input dataset.
        cutoff: Low-pass cutoff (Hz) that estimates gravity.
        order: Butterworth order.
        body: Modality of the body channels: ``wrist.acc.x`` -> ``wrist.<body>.x``.
        gravity: Modality of the gravity channels.

    Returns:
        The dataset with every ``acc`` channel replaced by its body and gravity parts.

    Raises:
        ValueError: If there is no accelerometer, or it has non-finite values (fill them first with
            :func:`~har_datasets.transforms.interpolate_missing`).
    """
    acc = [i for i, c in enumerate(ds.channels) if c.modality == "acc"]
    if not acc:
        raise ValueError("No accelerometer channels to separate")
    require_finite(ds, acc, "separate_gravity")
    other = [i for i in range(len(ds.channels)) if i not in acc]

    def renamed(i: int, modality: str) -> ChannelSpec:
        c = ds.channels[i]
        return ChannelSpec(placement=c.placement, modality=modality, axis=c.axis, unit=c.unit)

    body_channels = [renamed(i, body) for i in acc]
    grav_channels = [renamed(i, gravity) for i in acc]

    def fn(data: np.ndarray) -> np.ndarray:
        a = data[:, acc].astype(np.float64)
        g = estimate_gravity(a, ds.fs, cutoff, order)
        return np.concatenate([data[:, other], a - g, g], axis=1)

    return ds.map_sessions(fn, channels=(*[ds.channels[i] for i in other], *body_channels, *grav_channels))
