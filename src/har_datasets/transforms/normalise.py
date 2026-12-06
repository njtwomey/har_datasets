"""Per-session or per-subject normalisation.

Statistics come from the signals only (never labels). Per-subject scaling uses each subject's own recordings,
including test subjects' (unlabelled) data, which is standard but transductive; use ``scope="session"`` to
avoid even that.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import Literal

import numpy as np

from har_datasets.core.dataset import HARDataset
from har_datasets.transforms._select import channel_indices, require_finite

type Method = Literal["zscore", "robust", "minmax"]
type Scope = Literal["session", "subject"]


def _stats(data: np.ndarray, method: Method) -> tuple[np.ndarray, np.ndarray]:
    if method == "zscore":
        centre, scale = data.mean(axis=0), data.std(axis=0)
    elif method == "robust":
        q25, centre, q75 = np.percentile(data, [25, 50, 75], axis=0)
        scale = q75 - q25
    else:
        centre, scale = data.min(axis=0), data.max(axis=0) - data.min(axis=0)
    return centre, np.where(scale > 1e-8, scale, 1.0)


def normalise(
    ds: HARDataset, method: Method = "zscore", scope: Scope = "session", modalities: Iterable[str] | None = None
) -> HARDataset:
    """Normalise channels per session or per subject.

    Args:
        ds: Input dataset.
        method: ``zscore`` (mean/std), ``robust`` (median/IQR) or ``minmax`` (to [0, 1]).
        scope: Compute statistics per ``session`` or pooled per ``subject``.
        modalities: Only normalise these modalities (all but binary channels if None).

    Returns:
        The normalised dataset (units become dimensionless; channel units are left as metadata of origin).

    Raises:
        ValueError: If a normalised channel has non-finite values (one would turn the whole session or subject into
            NaN): fill them first with :func:`~har_datasets.transforms.interpolate_missing`.
    """
    idx = channel_indices(ds, modalities)
    if not idx:
        return ds
    require_finite(ds, idx, "normalise")
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(ds.sessions):
        groups.setdefault(s.subject if scope == "subject" else str(i), []).append(i)
    sessions = list(ds.sessions)
    for members in groups.values():
        pooled = np.concatenate([ds.sessions[i].data[:, idx] for i in members]).astype(np.float64)
        centre, scale = _stats(pooled, method)
        for i in members:
            data = sessions[i].data.copy()
            data[:, idx] = (data[:, idx] - centre) / scale
            sessions[i] = replace(sessions[i], data=data.astype(np.float32))
    return replace(ds, sessions=tuple(sessions))
