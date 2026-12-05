"""Helpers to restrict a transform to some channels."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from har_datasets.core.dataset import HARDataset


def channel_indices(ds: HARDataset, modalities: Iterable[str] | None) -> list[int]:
    """Indices of channels whose modality is in ``modalities`` (all channels if None)."""
    if modalities is None:
        return list(range(len(ds.channels)))
    wanted = {modalities} if isinstance(modalities, str) else set(modalities)
    return [i for i, c in enumerate(ds.channels) if c.modality in wanted]


def map_channels(
    ds: HARDataset, modalities: Iterable[str] | None, fn: Callable[[np.ndarray], np.ndarray]
) -> HARDataset:
    """Apply ``fn`` (samples x selected channels -> same shape) to the selected channels of every session."""
    idx = channel_indices(ds, modalities)
    if not idx:
        return ds

    def apply(data: np.ndarray) -> np.ndarray:
        out = data.copy()
        out[:, idx] = fn(data[:, idx].astype(np.float64))
        return out

    return ds.map_sessions(apply)
