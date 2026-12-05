"""Derived channels computed from existing ones."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from har_datasets.core.dataset import HARDataset
from har_datasets.core.info import ChannelSpec


def _triads(ds: HARDataset, modalities: Iterable[str]) -> dict[tuple[str, str], list[int]]:
    """Group x/y/z channel indices by (placement, modality)."""
    modalities = set(modalities)
    groups: dict[tuple[str, str], dict[str, int]] = {}
    for i, c in enumerate(ds.channels):
        if c.modality in modalities and c.axis in {"x", "y", "z"}:
            groups.setdefault((c.placement, c.modality), {})[c.axis] = i
    return {k: [v[a] for a in "xyz"] for k, v in groups.items() if len(v) == 3}


def add_magnitude(ds: HARDataset, modalities: Iterable[str] = ("acc", "gyro"), order: float | str = 2) -> HARDataset:
    """Append an orientation-invariant vector-norm channel per tri-axial sensor.

    Args:
        ds: Input dataset.
        modalities: Modalities whose x/y/z triads get a norm channel.
        order: Norm order across the axes: ``2`` (Euclidean, axis name ``norm``), ``1`` (``norm1``) or
            ``"inf"`` (``norminf``).

    Returns:
        The dataset with one extra channel per sensor.
    """
    triads = _triads(ds, modalities)
    if not triads:
        return ds
    cols = list(triads.values())
    q = np.inf if order in {"inf", np.inf} else float(order)
    axis = "norm" if q == 2 else f"norm{'inf' if np.isinf(q) else f'{q:g}'}"
    new = [
        ChannelSpec(placement=p, modality=m, axis=axis, unit=ds.channels[idx[0]].unit) for (p, m), idx in triads.items()
    ]

    def fn(data: np.ndarray) -> np.ndarray:
        norms = [np.linalg.norm(data[:, idx], ord=q, axis=1, keepdims=True) for idx in cols]
        return np.concatenate([data, *norms], axis=1)

    return ds.map_sessions(fn, channels=(*ds.channels, *new))


def add_jerk(ds: HARDataset, modalities: Iterable[str] = ("acc",)) -> HARDataset:
    """Append first-difference (jerk) channels ``<placement>.<modality>.d<axis>`` scaled by ``fs``."""
    modalities = set(modalities)
    idx = [i for i, c in enumerate(ds.channels) if c.modality in modalities]
    if not idx:
        return ds
    new = [
        ds.channels[i].model_copy(update={"axis": f"d{ds.channels[i].axis}", "unit": f"{ds.channels[i].unit}/s"})
        for i in idx
    ]

    def fn(data: np.ndarray) -> np.ndarray:
        d = np.diff(data[:, idx], axis=0, prepend=data[:1, idx]) * ds.fs
        return np.concatenate([data, d], axis=1)

    return ds.map_sessions(fn, channels=(*ds.channels, *new))
