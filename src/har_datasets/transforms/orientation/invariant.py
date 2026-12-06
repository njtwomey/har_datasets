"""Accelerometer signals that do not depend on how the device is worn, from a gravity estimate.

Projecting acceleration onto the estimated gravity direction gives components that do not depend on how the device
is rotated about it (:func:`vertical_horizontal`); :func:`add_tilt` gives the device's pitch and roll.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.signal import butter, sosfiltfilt

from har_datasets.core.dataset import HARDataset
from har_datasets.core.info import ChannelSpec
from har_datasets.transforms.derived import _triads


def _gravity(acc: np.ndarray, fs: float, cutoff: float) -> np.ndarray:
    sos = butter(3, cutoff, "low", fs=fs, output="sos")
    if len(acc) <= 3 * (2 * len(sos) + 1):
        return np.repeat(acc.mean(axis=0, keepdims=True), len(acc), axis=0)
    out: np.ndarray = sosfiltfilt(sos, acc, axis=0)
    return out


def vertical_horizontal(
    ds: HARDataset, modalities: Iterable[str] = ("acc",), cutoff: float = 0.3, keep: bool = True
) -> HARDataset:
    """Add ``vertical`` (along gravity, gravity removed) and ``horizontal`` (magnitude orthogonal to it) channels.

    Args:
        ds: Input dataset.
        modalities: Tri-axial modalities to project (accelerometers).
        cutoff: Low-pass cutoff (Hz) used to estimate gravity.
        keep: Keep the original x/y/z channels.

    Returns:
        The dataset with two new channels per sensor.
    """
    triads = _triads(ds, modalities)
    if not triads:
        return ds
    new = [
        ChannelSpec(placement=p, modality=m, axis=axis, unit=ds.channels[idx[0]].unit)
        for (p, m), idx in triads.items()
        for axis in ("vertical", "horizontal")
    ]
    dropped = {i for idx in triads.values() for i in idx} if not keep else set()
    kept = [i for i in range(len(ds.channels)) if i not in dropped]

    def fn(data: np.ndarray) -> np.ndarray:
        cols = [data[:, kept]]
        for idx in triads.values():
            acc = data[:, idx].astype(np.float64)
            g = _gravity(acc, ds.fs, cutoff)
            g_hat = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
            dyn = acc - g
            vertical = (dyn * g_hat).sum(axis=1, keepdims=True)
            horizontal = np.linalg.norm(dyn - vertical * g_hat, axis=1, keepdims=True)
            cols += [vertical, horizontal]
        return np.concatenate(cols, axis=1)

    return ds.map_sessions(fn, channels=(*(ds.channels[i] for i in kept), *new))


def add_tilt(ds: HARDataset, modalities: Iterable[str] = ("acc",), cutoff: float = 0.3) -> HARDataset:
    """Add pitch and roll angles (radians) of each accelerometer from its low-passed gravity estimate.

    Channels are ``<placement>.tilt.pitch`` and ``<placement>.tilt.roll``. Useful for posture (sitting vs lying).
    """
    triads = _triads(ds, modalities)
    if not triads:
        return ds
    new = [
        ChannelSpec(placement=p, modality="tilt", axis=axis, unit="rad")
        for (p, _), _ in triads.items()
        for axis in ("pitch", "roll")
    ]

    def fn(data: np.ndarray) -> np.ndarray:
        cols = [data]
        for idx in triads.values():
            gx, gy, gz = _gravity(data[:, idx].astype(np.float64), ds.fs, cutoff).T
            pitch = np.arctan2(-gx, np.sqrt(gy**2 + gz**2))
            roll = np.arctan2(gy, gz)
            cols += [pitch[:, None], roll[:, None]]
        return np.concatenate(cols, axis=1)

    return ds.map_sessions(fn, channels=(*ds.channels, *new))
