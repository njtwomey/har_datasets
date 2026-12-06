"""Helpers to restrict a transform to some channels."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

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


def require_finite(ds: HARDataset, idx: Sequence[int], what: str) -> None:
    """Refuse non-finite values (NaN or inf) in the channels ``idx`` of any session.

    Transforms that combine samples over time (filters, resampling, normalisation, gravity estimates) would spread one
    missing value over its neighbours, its whole session or even its subject, so they call this first. Transforms
    that work sample by sample (clipping, rotating, vector norms) keep a NaN where it is instead.

    Args:
        ds: The dataset about to be transformed.
        idx: Channel indices the transform reads.
        what: The transform's name, for the message.

    Raises:
        ValueError: Naming the first session and channels with non-finite values, and how to fill them.
    """
    if not idx:
        return
    every = len(idx) == len(ds.channels)
    for i, s in enumerate(ds.sessions):
        if np.isfinite(s.data if every else s.data[:, list(idx)]).all():
            continue
        bad = [ds.channels[c].name for c in idx if not np.isfinite(s.data[:, c]).all()]
        raise ValueError(
            f"{what}: session {i} (subject {s.subject}) of {ds.name} has NaN or infinite values in {bad[:3]}"
            f"{' and more' if len(bad) > 3 else ''}. Fill short gaps and split sessions at long ones first, with "
            "interpolate_missing (the Interpolate step)"
        )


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
