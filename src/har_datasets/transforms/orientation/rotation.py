"""Rotating devices: every sensor of a device turned by the same rotation, and checking that they agree.

A device (one placement) can carry several tri-axial sensors: accelerometer, gyroscope, magnetometer, and signals
derived from them (``acc_body``, ``acc_lp``, jerk ``dx/dy/dz``). Wearing it differently turns every one of them by the
same rotation ``R``, so :func:`rotate` replaces every measured vector ``v`` of a placement by ``R v`` at once. Only
proper rotations (determinant +1) are allowed (:func:`as_rotation`). :func:`gyro_agreement` checks on real data that a
device's sensors share a frame.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from har_datasets.core.channels import VECTOR_AXES, complete_vectors, find_vectors
from har_datasets.core.dataset import HARDataset
from har_datasets.core.info import ChannelSpec
from har_datasets.core.types import FloatArray
from har_datasets.core.windows import Windows

#: modalities measured in the device's own frame; modalities derived from them (``acc_body``, ``acc_lp``) turn too
FRAME_MODALITIES = ("acc", "gyro", "mag")

#: what a rotation is estimated and applied per: each session, each subject, or the whole dataset
type By = Literal["session", "subject", "dataset"]
#: which rotations to consider: any, or only the 24 that map axes onto axes (multiples of 90 degrees)
type Rotations = Literal["any", "cube"]
type Key = tuple[str, str]  # (group, placement)


def _cube_rotations() -> FloatArray:
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            m[range(3), perm] = signs
            if np.linalg.det(m) > 0:
                out.append(m)
    return np.array(out)


_CUBE = _cube_rotations()


def cube_rotations() -> FloatArray:
    """The 24 rotations that map axes onto axes: axes swapped and inverted, as a device turned by 90 degrees.

    Returns:
        An array of shape (24, 3, 3); the first is the identity.
    """
    return _CUBE.copy()


def as_rotation(matrix: ArrayLike, *, atol: float = 1e-3) -> FloatArray:
    """``matrix`` as a checked 3 x 3 rotation: the exact rotation nearest to it.

    A rotation copied at printed precision (four decimals, say, from :meth:`Alignment.table` or a paper) is not
    quite orthonormal. Within ``atol`` it is accepted and replaced by the nearest rotation (in the Frobenius norm,
    from its singular value decomposition), so what is stored and applied is exactly a rotation.

    Args:
        matrix: A 3 x 3 matrix.
        atol: Largest entry of ``R Rᵀ - I`` accepted.

    Returns:
        The nearest rotation, as float64.

    Raises:
        ValueError: If it is not 3 x 3, not orthonormal within ``atol``, or is a mirror (determinant -1).

    Example:
        >>> r = as_rotation([[0.7071, -0.7071, 0], [0.7071, 0.7071, 0], [0, 0, 1]])  # 45 degrees, 4 decimals
        >>> bool(np.allclose(r @ r.T, np.eye(3), atol=1e-12)), round(rotation_angle(r), 6)
        (True, 45.0)
    """
    r = np.asarray(matrix, dtype=np.float64)
    if r.shape != (3, 3) or not np.isfinite(r).all() or not np.allclose(r @ r.T, np.eye(3), atol=atol):
        raise ValueError(f"A rotation is a 3 x 3 orthonormal matrix, got {np.asarray(matrix).tolist()}")
    if np.linalg.det(r) < 0:
        raise ValueError(
            "This matrix is a mirror (determinant -1), not a rotation. No way of wearing a device mirrors it, and "
            "a mirrored gyroscope would disagree with the accelerometer and magnetometer about which way it turns"
        )
    u, _, vt = np.linalg.svd(r)
    nearest: FloatArray = u @ vt
    return nearest


def rotation_angle(rotation: ArrayLike) -> float:
    """The angle of a rotation, in degrees (0 for the identity, at most 180)."""
    return float(np.degrees(Rotation.from_matrix(as_rotation(rotation)).magnitude()))


def in_device_frame(modality: str) -> bool:
    """Whether a modality is measured in the device's frame, so turns with it: ``acc``, ``gyro``, ``mag`` or derived."""
    return any(modality == m or modality.startswith(f"{m}_") for m in FRAME_MODALITIES)


def device_vectors(
    channels: Sequence[ChannelSpec], placements: Iterable[str] | None = None
) -> dict[str, list[tuple[int, int, int]]]:
    """Channel indices of every vector that turns with its device, per placement.

    A vector is the ``x/y/z`` (or ``dx/dy/dz``) triad of a modality measured in the device frame.

    Raises:
        ValueError: If such a modality has only some of its axes: it could not be rotated.
    """
    wanted = None if placements is None else set(placements)
    out: dict[str, list[tuple[int, int, int]]] = {}
    for v in find_vectors((c.name for c in channels), VECTOR_AXES):
        if (wanted is not None and v.placement not in wanted) or not in_device_frame(v.modality):
            continue
        if not v.complete:
            raise ValueError(f"Cannot rotate {v.sensor}: axes {v.missing} are missing (keep all three)")
        x, y, z = v.indices
        out.setdefault(v.placement, []).append((x, y, z))
    return out


def _groups(data: HARDataset | Windows, by: By) -> list[str]:
    """The group of every session (of a dataset) or window (of windows)."""
    if isinstance(data, HARDataset):
        if by == "session":
            return [f"{s.subject}/{i}" for i, s in enumerate(data.sessions)]
        return [s.subject if by == "subject" else data.name for s in data.sessions]
    subjects = [str(s) for s in data.subjects]
    if by == "session":
        return [f"{s}/{k}" for s, k in zip(subjects, data.sessions.tolist(), strict=True)]
    if by == "subject":
        return subjects
    return [s.split(":", 1)[0] if ":" in s else data.dataset for s in subjects]


def _turn_rows(data: np.ndarray, vectors: Sequence[tuple[int, int, int]], r: FloatArray) -> None:
    """Rotate the vectors of ``data`` (samples x channels) in place."""
    for idx in vectors:
        cols = list(idx)
        data[:, cols] = (data[:, cols].astype(np.float64) @ r.T).astype(data.dtype)


def _turn_windows(x: np.ndarray, rows: np.ndarray, vectors: Sequence[tuple[int, int, int]], r: FloatArray) -> None:
    """Rotate the vectors of the windows ``x[rows]`` (windows x channels x time) in place."""
    for idx in vectors:
        cols = list(idx)
        block = x[np.ix_(rows, cols)].astype(np.float64)
        x[np.ix_(rows, cols)] = np.einsum("ij,njt->nit", r, block).astype(x.dtype)


@overload
def _apply(data: HARDataset, rotations: Mapping[Key, FloatArray], by: By) -> HARDataset: ...
@overload
def _apply(data: Windows, rotations: Mapping[Key, FloatArray], by: By) -> Windows: ...
def _apply(data: HARDataset | Windows, rotations: Mapping[Key, FloatArray], by: By) -> HARDataset | Windows:
    """``data`` with the devices of every group turned by ``rotations[(group, placement)]``."""
    if not rotations:
        raise ValueError("No rotations to apply")
    devices = device_vectors(data.channels, {p for _, p in rotations})
    groups = _groups(data, by)
    missing = sorted({(g, p) for g in groups for p in devices} - set(rotations))
    if missing:
        raise ValueError(f"No rotation for {len(missing)} (group, placement) pairs, e.g. {missing[:3]}")
    if isinstance(data, HARDataset):
        sessions = []
        for s, g in zip(data.sessions, groups, strict=True):
            d = s.data.copy()
            for p, vectors in devices.items():
                _turn_rows(d, vectors, rotations[(g, p)])
            sessions.append(replace(s, data=d))
        return replace(data, sessions=tuple(sessions))
    keys = np.asarray(groups)
    x = data.X.copy()
    views = {name: v.X.copy() for name, v in data.views.items()}
    for g in np.unique(keys).tolist():
        rows = np.flatnonzero(keys == g)
        for p, vectors in devices.items():
            _turn_windows(x, rows, vectors, rotations[(g, p)])
            for vx in views.values():
                _turn_windows(vx, rows, vectors, rotations[(g, p)])
    return replace(data, X=x, views={name: replace(v, X=views[name]) for name, v in data.views.items()})


@overload
def rotate(
    data: HARDataset, rotation: ArrayLike | Mapping[str, ArrayLike], *, placements: Iterable[str] | None = None
) -> HARDataset: ...
@overload
def rotate(
    data: Windows, rotation: ArrayLike | Mapping[str, ArrayLike], *, placements: Iterable[str] | None = None
) -> Windows: ...
def rotate(
    data: HARDataset | Windows,
    rotation: ArrayLike | Mapping[str, ArrayLike],
    *,
    placements: Iterable[str] | None = None,
) -> HARDataset | Windows:
    """Turn devices: every vector of a placement (accelerometer, gyroscope, magnetometer, ...) by the same rotation.

    Args:
        data: A dataset or windows.
        rotation: A 3 x 3 rotation for every placement, or one per placement (``{"wrist": R}``).
        placements: With a single rotation, the placements to turn (default: every placement).

    Returns:
        The same kind of data, channels unchanged, with each vector ``v`` of a turned device replaced by ``R v``.

    Raises:
        ValueError: If a rotation is not one (see :func:`as_rotation`), a placement has no vectors, or a vector
            has only some of its axes.

    Example:
        >>> turned = rotate(ds, cube_rotations()[5], placements=["wrist"])
    """
    if isinstance(rotation, Mapping):
        per_placement = {str(p): as_rotation(r) for p, r in rotation.items()}
    else:
        r = as_rotation(rotation)
        per_placement = dict.fromkeys(device_vectors(data.channels, placements), r)
        if placements is not None:
            per_placement |= dict.fromkeys(placements, r)
    devices = device_vectors(data.channels, per_placement)
    absent = sorted(set(per_placement) - set(devices))
    if absent or not devices:
        raise ValueError(f"No accelerometer, gyroscope or magnetometer vectors at {absent or 'any placement'}")
    groups = dict.fromkeys(_groups(data, "dataset"))
    return _apply(data, {(g, p): r for g in groups for p, r in per_placement.items()}, "dataset")


def _modality_columns(
    channels: Sequence[ChannelSpec], placement: str, modalities: Sequence[str]
) -> dict[str, list[int]]:
    """The x/y/z channel indices of each of ``modalities`` that ``placement`` has."""
    found = {v.sensor: v.indices for v in complete_vectors(c.name for c in channels)}
    out = {m: found[f"{placement}.{m}"] for m in modalities if f"{placement}.{m}" in found}
    if not out:
        raise ValueError(f"{placement} has none of {list(modalities)} as x/y/z: nothing to estimate orientation from")
    return out


def gyro_agreement(
    ds: HARDataset, placement: str, vector: str = "mag", *, cutoff: float = 2.0, max_sessions: int | None = 20
) -> float:
    """How well a device's gyroscope explains how a fixed direction turns in its frame (1 is perfect).

    A vector fixed in the world, such as the Earth's magnetic field (``vector="mag"``) or gravity (the low-passed
    accelerometer, ``"acc"``, mixed with the wearer's own acceleration), seen from a device turning at angular
    velocity ``w`` changes as ``dv/dt = v x w``. The score is the share of the variance of ``dv/dt`` that ``v x w``
    explains (R², both low-passed at ``cutoff`` Hz). It stays the same when every sensor of the device is turned by
    one rotation, and drops when they are not turned together, so it checks that a dataset's sensors share a
    frame.

    Raises:
        ValueError: If the placement lacks the gyroscope or the vector, or no session is long enough.
    """
    cols = _modality_columns(ds.channels, placement, [vector, "gyro"])
    if len(cols) < 2:
        raise ValueError(f"{placement} needs x/y/z of both {vector} and gyro")
    sos = butter(2, cutoff, fs=ds.fs, output="sos")
    unexplained = total = 0.0
    for s in ds.sessions[:max_sessions]:
        d = s.data[:, cols[vector] + cols["gyro"]].astype(np.float64)
        d = d[~np.isnan(d).any(axis=1)]
        if len(d) < 10 * ds.fs:
            continue
        v = sosfiltfilt(sos, d[:, :3], axis=0)
        w = sosfiltfilt(sos, d[:, 3:], axis=0)
        dv = np.gradient(v, axis=0) * ds.fs
        unexplained += float(np.sum((dv - np.cross(v, w)) ** 2))
        total += float(np.sum(dv**2))
    if total == 0:
        raise ValueError(f"No session of {ds.name} is long enough to measure")
    return 1 - unexplained / total
