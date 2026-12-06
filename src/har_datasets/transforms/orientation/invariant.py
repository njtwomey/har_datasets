"""Accelerometer signals that do not depend on how the device is worn, from a gravity estimate.

Projecting acceleration onto the estimated gravity direction gives components that do not depend on how the device
is rotated about it (:func:`vertical_horizontal`); :func:`add_tilt` gives the device's pitch and roll.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from har_datasets.core.channels import complete_vectors
from har_datasets.core.dataset import HARDataset
from har_datasets.core.info import ChannelSpec
from har_datasets.transforms._select import require_finite
from har_datasets.transforms.filters import estimate_gravity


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

    Raises:
        ValueError: If a projected accelerometer has non-finite values (the gravity low-pass would spread them): fill
            them first with :func:`~har_datasets.transforms.interpolate_missing`.
    """
    triads = [v.indices for v in complete_vectors(ds.channel_names, modalities)]
    if not triads:
        return ds
    require_finite(ds, [i for idx in triads for i in idx], "vertical_horizontal")
    new = [
        ChannelSpec(placement=c.placement, modality=c.modality, axis=axis, unit=c.unit)
        for c in (ds.channels[idx[0]] for idx in triads)
        for axis in ("vertical", "horizontal")
    ]
    dropped = {i for idx in triads for i in idx} if not keep else set()
    kept = [i for i in range(len(ds.channels)) if i not in dropped]

    def fn(data: np.ndarray) -> np.ndarray:
        cols = [data[:, kept]]
        for idx in triads:
            acc = data[:, idx].astype(np.float64)
            g = estimate_gravity(acc, ds.fs, cutoff)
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

    Raises:
        ValueError: If an accelerometer has non-finite values (the gravity low-pass would spread them): fill them
            first with :func:`~har_datasets.transforms.interpolate_missing`.
    """
    triads = [v.indices for v in complete_vectors(ds.channel_names, modalities)]
    if not triads:
        return ds
    require_finite(ds, [i for idx in triads for i in idx], "add_tilt")
    new = [
        ChannelSpec(placement=ds.channels[idx[0]].placement, modality="tilt", axis=axis, unit="rad")
        for idx in triads
        for axis in ("pitch", "roll")
    ]

    def fn(data: np.ndarray) -> np.ndarray:
        cols = [data]
        for idx in triads:
            gx, gy, gz = estimate_gravity(data[:, idx].astype(np.float64), ds.fs, cutoff).T
            pitch = np.arctan2(-gx, np.sqrt(gy**2 + gz**2))
            roll = np.arctan2(gy, gz)
            cols += [pitch[:, None], roll[:, None]]
        return np.concatenate(cols, axis=1)

    return ds.map_sessions(fn, channels=(*ds.channels, *new))
