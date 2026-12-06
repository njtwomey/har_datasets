"""Helpers to restrict a transform to some channels."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from har_datasets.core.dataset import HARDataset


def channel_indices(ds: HARDataset, modalities: Iterable[str] | None) -> list[int]:
    """Indices of channels whose modality is in ``modalities``.

    If None: every channel except binary ones (0/1 states such as a motion sensor, see
    :data:`~har_datasets.core.vocabulary.ModalityKind`), which value transforms change only when named.
    """
    if modalities is None:
        return [i for i, c in enumerate(ds.channels) if c.kind != "binary"]
    wanted = {modalities} if isinstance(modalities, str) else set(modalities)
    return [i for i, c in enumerate(ds.channels) if c.modality in wanted]


def map_channels(
    ds: HARDataset, modalities: Iterable[str] | None, fn: Callable[[np.ndarray], np.ndarray]
) -> HARDataset:
    """Apply ``fn`` (samples x selected channels -> same shape) to the selected channels of every session.

    The channels are those of :func:`channel_indices`: of ``modalities``, or every non-binary channel if None.
    """
    idx = channel_indices(ds, modalities)
    if not idx:
        return ds

    def apply(data: np.ndarray) -> np.ndarray:
        out = data.copy()
        out[:, idx] = fn(data[:, idx].astype(np.float64))
        return out

    return ds.map_sessions(apply)
