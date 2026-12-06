"""Aligning devices: the rotation that brings each session's (subject's, dataset's) devices into a reference frame.

:func:`align` compares moments that turn with the device (:class:`Signature`: the direction of gravity, the
covariances of the accelerometer and gyroscope and their cross-covariance) between each group and a reference,
over the 24 rotations that map axes onto axes, then refines the best few over every rotation
(:func:`estimate_rotation`). The reference is another dataset, or the frame the target's own groups share. The
result is an :class:`Alignment`: rotations as data, applied with :meth:`Alignment.apply` to a dataset or windows.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, overload

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from har_datasets.core.dataset import HARDataset
from har_datasets.core.types import FloatArray
from har_datasets.core.windows import Windows
from har_datasets.transforms.orientation.rotation import (
    _CUBE,
    By,
    Key,
    Rotations,
    _apply,
    _groups,
    _modality_columns,
    device_vectors,
    rotation_angle,
)

type Moments = tuple[FloatArray, list[FloatArray]]
#: which samples describe a group: those with an activity label (when it has any), or all
type Samples = Literal["labelled", "all"]


@dataclass(frozen=True)
class Signature:
    """Moments of a device's signals that turn with it, for comparing orientations.

    Sums rather than means, so the signatures of several sessions add up (``a + b``): the number of samples, the sum
    of each modality's vectors and the sum of the outer products of each pair of modalities. Turning the device
    by ``R`` turns a sum ``s`` into ``R s`` and an outer-product sum ``S`` into ``R S Rᵀ`` (:meth:`rotated`), whatever
    the data.
    """

    n: int
    first: Mapping[str, FloatArray]
    second: Mapping[tuple[str, str], FloatArray]

    def rotated(self, rotation: ArrayLike) -> Signature:
        """The signature of the same signals with the device turned by ``rotation``."""
        r = np.asarray(rotation, dtype=np.float64)
        return Signature(
            self.n, {m: r @ s for m, s in self.first.items()}, {k: r @ s @ r.T for k, s in self.second.items()}
        )

    def __add__(self, other: Signature) -> Signature:
        """The signature of both sets of samples together."""
        return Signature(
            self.n + other.n,
            {m: s + other.first[m] for m, s in self.first.items()},
            {k: s + other.second[k] for k, s in self.second.items()},
        )

    def moments(self) -> Moments:
        """The direction of the first modality's mean (gravity, for an accelerometer) and the covariance blocks.

        Each block is scaled to unit (Frobenius) norm, so devices are compared by the shape of their movement,
        not its strength.
        """
        n = max(self.n, 1)
        means = {m: s / n for m, s in self.first.items()}
        mean = means[next(iter(means))]
        direction = mean / max(float(np.linalg.norm(mean)), 1e-12)
        blocks = []
        for (a, b), s in self.second.items():
            c = s / n - np.outer(means[a], means[b])
            norm = float(np.linalg.norm(c))
            blocks.append(c / norm if norm > 1e-12 else c)
        return direction, blocks


def _signature_of(vectors: Mapping[str, np.ndarray]) -> Signature:
    """The signature of samples: one (n, 3) array per modality; rows with a NaN are left out."""
    stacked = np.hstack(list(vectors.values()))
    ok = ~np.isnan(stacked).any(axis=1)
    clean = {m: np.asarray(v[ok], dtype=np.float64) for m, v in vectors.items()}
    mods = list(clean)
    first = {m: v.sum(axis=0) for m, v in clean.items()}
    second = {(a, b): clean[a].T @ clean[b] for i, a in enumerate(mods) for b in mods[i:]}
    return Signature(int(ok.sum()), first, second)


def signatures(
    data: HARDataset | Windows,
    by: By = "session",
    *,
    placements: Iterable[str] | None = None,
    modalities: Sequence[str] = ("acc", "gyro"),
    samples: Samples = "labelled",
) -> dict[Key, Signature]:
    """The :class:`Signature` of every (group, placement).

    Args:
        data: A dataset or windows.
        by: Group by session, subject or dataset.
        placements: Placements to describe (default: every placement with one of ``modalities``).
        modalities: Modalities to use, the first giving the direction of the mean (gravity). The magnetometer is
            left out by default: the Earth's field points differently in different places.
        samples: ``"labelled"``: only samples (or windows) with an activity label, when a group has any. Recordings
            often include set-up periods (the device in the hand, put on, taken off) that would mislead the estimate.
            ``"all"``: every sample.
    """
    candidates = list(placements) if placements is not None else sorted(device_vectors(data.channels))
    columns: dict[str, dict[str, list[int]]] = {}
    for p in candidates:
        try:
            columns[p] = _modality_columns(data.channels, p, modalities)
        except ValueError:
            if placements is not None:
                raise
    groups = _groups(data, by)
    out: dict[Key, Signature] = {}
    if isinstance(data, HARDataset):
        labelled_groups = {g for s, g in zip(data.sessions, groups, strict=True) if (s.labels >= 0).any()}
        for s, g in zip(data.sessions, groups, strict=True):
            keep = s.labels >= 0 if samples == "labelled" and g in labelled_groups else np.ones(len(s.labels), bool)
            for p, cols in columns.items():
                sig = _signature_of({m: s.data[keep][:, c] for m, c in cols.items()})
                out[(g, p)] = out[(g, p)] + sig if (g, p) in out else sig
        return out
    keys = np.asarray(groups)
    labelled = data.y != ""
    for g in np.unique(keys).tolist():
        rows = np.flatnonzero(keys == g)
        if samples == "labelled" and labelled[rows].any():
            rows = rows[labelled[rows]]
        for p, cols in columns.items():
            out[(g, p)] = _signature_of(
                {m: data.X[np.ix_(rows, c)].transpose(0, 2, 1).reshape(-1, 3) for m, c in cols.items()}
            )
    return out


def _distance(ref: Moments, target: Moments, r: FloatArray) -> float:
    direction = float(np.sum((ref[0] - r @ target[0]) ** 2))
    return direction + sum(float(np.sum((a - r @ b @ r.T) ** 2)) for a, b in zip(ref[1], target[1], strict=True))


def distance(reference: Signature, target: Signature, rotation: ArrayLike | None = None) -> float:
    """How unlike ``reference`` the ``target`` device is once turned by ``rotation`` (0: the same moments)."""
    r = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
    return _distance(reference.moments(), target.moments(), r)


def estimate_rotation(
    reference: Signature, target: Signature, rotations: Rotations = "any", *, starts: int = 3
) -> tuple[FloatArray, float]:
    """The rotation that turns ``target`` most nearly into ``reference``, and the distance left.

    Each of the 24 rotations of :func:`cube_rotations` is tried; with ``rotations="any"`` the best ``starts`` of them
    are refined over all rotations (Nelder-Mead on the rotation vector).

    Raises:
        ValueError: If the two signatures do not describe the same modalities.
    """
    if list(reference.second) != list(target.second):
        raise ValueError(f"Different modalities: {list(reference.first)} vs {list(target.first)}")
    ref, tgt = reference.moments(), target.moments()
    scores = np.array([_distance(ref, tgt, r) for r in _CUBE])
    best = int(scores.argmin())
    found, value = _CUBE[best].copy(), float(scores[best])
    if rotations == "cube":
        return found, value
    for i in np.argsort(scores)[:starts].tolist():
        res = minimize(
            lambda v: _distance(ref, tgt, Rotation.from_rotvec(v).as_matrix()),
            Rotation.from_matrix(_CUBE[i]).as_rotvec(),
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 2000},
        )
        if float(res.fun) < value:
            found, value = Rotation.from_rotvec(res.x).as_matrix(), float(res.fun)
    return found, value


@dataclass(frozen=True)
class Alignment:
    """A rotation per (group, placement): from :func:`align` (or :meth:`random`), applied with :meth:`apply`.

    Attributes:
        by: What the groups are: sessions, subjects or datasets.
        rotations: ``(group, placement)`` -> 3 x 3 rotation.
        samples: ``(group, placement)`` -> number of samples the rotation was estimated from.
        before: Distance to the reference before turning (see :func:`distance`).
        after: Distance after.
    """

    by: By
    rotations: Mapping[Key, FloatArray]
    samples: Mapping[Key, int] = field(default_factory=dict)
    before: Mapping[Key, float] = field(default_factory=dict)
    after: Mapping[Key, float] = field(default_factory=dict)

    def __repr__(self) -> str:
        angles = [rotation_angle(r) for r in self.rotations.values()]
        placements = sorted({p for _, p in self.rotations})
        return (
            f"Alignment(by={self.by!r}, groups={len({g for g, _ in self.rotations})}, placements={placements}, "
            f"median angle={np.median(angles):.0f} deg)"
        )

    @overload
    def apply(self, data: HARDataset) -> HARDataset: ...
    @overload
    def apply(self, data: Windows) -> Windows: ...
    def apply(self, data: HARDataset | Windows) -> HARDataset | Windows:
        """Turn the devices of every group of ``data`` by its rotation.

        Raises:
            ValueError: If a group of ``data`` has no rotation.
        """
        return _apply(data, self.rotations, self.by)

    def inverse(self) -> Alignment:
        """The rotations that undo these."""
        return replace(self, rotations={k: r.T.copy() for k, r in self.rotations.items()}, before={}, after={})

    def table(self) -> pd.DataFrame:
        """One row per (group, placement): samples, angle and axis of the rotation, distance before and after."""
        rows = []
        for (g, p), r in self.rotations.items():
            rotvec = Rotation.from_matrix(r).as_rotvec()
            angle = float(np.linalg.norm(rotvec))
            axis = rotvec / angle if angle > 1e-9 else np.zeros(3)
            rows.append({
                self.by: g, "placement": p, "samples": self.samples.get((g, p)), "angle": float(np.degrees(angle)),
                "axis": tuple(np.round(axis, 2).tolist()), "before": self.before.get((g, p)),
                "after": self.after.get((g, p)),
            })  # fmt: skip
        return pd.DataFrame(rows)

    @classmethod
    def random(
        cls,
        data: HARDataset | Windows,
        by: By = "session",
        rotations: Rotations = "any",
        *,
        seed: int = 0,
        placements: Iterable[str] | None = None,
    ) -> Alignment:
        """Random rotations, one per (group, placement): devices as if worn every which way.

        Reproducible: a rotation depends only on ``seed``, the group and the placement.
        """
        devices = device_vectors(data.channels, placements)
        out: dict[Key, FloatArray] = {}
        for g in dict.fromkeys(_groups(data, by)):
            for p in devices:
                rng = np.random.default_rng([seed, zlib.crc32(f"{g}\x1f{p}".encode())])
                if rotations == "cube":
                    out[(g, p)] = _CUBE[int(rng.integers(len(_CUBE)))].copy()
                else:
                    out[(g, p)] = Rotation.random(random_state=rng).as_matrix()
        return cls(by=by, rotations=out)


def _reference(
    reference: HARDataset | Windows | Mapping[str, Signature],
    placements: list[str],
    modalities: Sequence[str],
    samples: Samples,
) -> dict[str, Signature]:
    if isinstance(reference, Mapping):
        return dict(reference)
    available = [p for p in placements if p in device_vectors(reference.channels)]
    out: dict[str, Signature] = {}
    sigs = signatures(reference, "dataset", placements=available, modalities=modalities, samples=samples)
    for (_, p), s in sigs.items():
        out[p] = out[p] + s if p in out else s
    return out


def _nearest_to_worn(
    found: Mapping[Key, tuple[FloatArray, float]], sigs: Mapping[Key, Signature], rotations: Rotations
) -> dict[Key, tuple[FloatArray, float]]:
    """The same alignment, turned as a whole so that it moves the devices as little as possible.

    Aligning groups to one another fixes their orientation only relative to each other. Of all the shared frames,
    this picks the one nearest to how the devices were worn: the rotation ``G`` that brings ``G R_g`` closest to the
    identity, on average over the groups (weighted by samples), so data that needed no alignment keeps its frame.
    With ``rotations="cube"``, ``G`` is the nearest of the 24 cube rotations.
    """
    out: dict[Key, tuple[FloatArray, float]] = {}
    for placement in {p for _, p in found}:
        keys = [k for k in found if k[1] == placement]
        total = sum(sigs[k].n * found[k][0] for k in keys)
        u, _, vt = np.linalg.svd(np.asarray(total, dtype=np.float64))
        g = vt.T @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(vt.T @ u.T)))]) @ u.T
        if rotations == "cube":
            g = _CUBE[int(np.argmax([np.trace(c.T @ g) for c in _CUBE]))]
        out |= {k: (g @ found[k][0], found[k][1]) for k in keys}
    return out


def align(
    target: HARDataset | Windows,
    reference: HARDataset | Windows | Mapping[str, Signature] | None = None,
    *,
    by: By = "session",
    rotations: Rotations = "any",
    placements: Iterable[str] | None = None,
    modalities: Sequence[str] = ("acc", "gyro"),
    samples: Samples = "labelled",
    iterations: int = 3,
) -> Alignment:
    """Estimate the rotation that brings each group's devices into a reference frame.

    Args:
        target: The dataset or windows to align.
        reference: Data whose frame to align to (another dataset, or windows in the same layout), or its
            signatures per placement. None: the frame the target's groups share. That starts as the frame of the
            group with the most samples and is re-estimated from all the aligned groups ``iterations`` times, as in
            generalised Procrustes analysis; of the frames the groups can share, the one nearest to how the devices
            were worn is kept (data that needs no alignment is hardly moved).
        by: One rotation per session, per subject, or per dataset (windows of a pool, whose subjects are
            ``<dataset>:<subject>``, have one group per dataset).
        rotations: ``"any"`` rotation, or ``"cube"``: only axes swapped or inverted (multiples of 90 degrees).
        placements: Placements to align (default: every one with the modalities). Each is a device of its own.
        modalities: Modalities to estimate from; every vector of the device turns when the alignment is applied.
        samples: Estimate from ``"labelled"`` samples only (the default, when a group has any; see
            :func:`signatures`) or from ``"all"``.
        iterations: Rounds of re-estimating the shared frame (without ``reference``).

    Returns:
        An :class:`Alignment`; ``alignment.apply(target)`` turns the devices.

    Raises:
        ValueError: If the reference lacks a placement of the target.

    Example:
        >>> alignment = align(target_windows, source_windows, by="dataset")  # doctest: +SKIP
        >>> aligned = alignment.apply(target_windows)  # doctest: +SKIP
    """
    sigs = signatures(target, by, placements=placements, modalities=modalities, samples=samples)
    used = sorted({p for _, p in sigs})
    found: dict[Key, tuple[FloatArray, float]] = {}
    if reference is not None:
        refs = _reference(reference, used, modalities, samples)
        absent = [p for p in used if p not in refs]
        if absent:
            raise ValueError(f"The reference has no {absent}")
        found = {k: estimate_rotation(refs[k[1]], s, rotations) for k, s in sigs.items()}
    else:
        refs = {p: max((s for k, s in sigs.items() if k[1] == p), key=lambda s: s.n) for p in used}
        for _ in range(max(iterations, 1)):
            found = {k: estimate_rotation(refs[k[1]], s, rotations) for k, s in sigs.items()}
            found = _nearest_to_worn(found, sigs, rotations)
            refs = {}
            for k, s in sigs.items():
                turned = s.rotated(found[k][0])
                refs[k[1]] = refs[k[1]] + turned if k[1] in refs else turned
    return Alignment(
        by=by,
        rotations={k: r for k, (r, _) in found.items()},
        samples={k: s.n for k, s in sigs.items()},
        before={k: distance(refs[k[1]], s) for k, s in sigs.items()},
        after={k: d for k, (_, d) in found.items()},
    )
