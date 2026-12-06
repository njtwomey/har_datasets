"""Aligning devices: the rotation that brings each session's (subject's, dataset's) devices into a reference frame.

:func:`align` compares moments that turn with the device (:class:`Signature`: the direction of gravity, the
covariances of the accelerometer and gyroscope and their cross-covariance) between each group and a reference,
over the 24 rotations that map axes onto axes, then refines the best few over every rotation
(:func:`estimate_rotation`). The reference is another dataset, or the frame the target's own groups share. The
result is an :class:`Alignment`: rotations as data, applied with :meth:`Alignment.apply` to a dataset or windows.

Labels are only ever read on the reference side: the target's rotations come from all its samples, so aligning a
test subject does not depend on annotations a deployed model would not have.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, overload

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

from har_datasets.core.dataset import HARDataset
from har_datasets.core.types import FloatArray, IntArray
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
#: which samples describe a group: those with a label of the target task (when it has any), or all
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


def _window_signatures(
    X: NDArray[np.floating[Any]],
    columns: Mapping[str, list[int]],
    group: IntArray,
    keep: NDArray[np.bool_],
    groups: int,
) -> list[Signature]:
    """The :class:`Signature` of each group's windows (the rows of ``X`` where ``keep``), all groups at once.

    Each window's sums are taken over its samples (a block of windows at a time), then added up per group. Samples
    with a NaN in any of the modalities are left out, as in :func:`_signature_of`. Every group needs a window.
    """
    rows = np.flatnonzero(keep)
    rows = rows[np.argsort(group[rows], kind="stable")]  # by group
    mods = list(columns)
    pairs = [(a, b) for i, a in enumerate(mods) for b in mods[i:]]
    n = np.zeros(len(rows))
    first = {m: np.zeros((len(rows), 3)) for m in mods}
    second = {k: np.zeros((len(rows), 3, 3)) for k in pairs}
    for lo in range(0, len(rows), _BLOCK):
        block = rows[lo : lo + _BLOCK]
        vectors = {m: np.asarray(X[np.ix_(block, c)], dtype=np.float64) for m, c in columns.items()}  # (b, 3, T)
        ok = ~np.any([np.isnan(v).any(axis=1) for v in vectors.values()], axis=0)
        clean = {m: np.where(ok[:, None, :], v, 0.0) for m, v in vectors.items()}
        n[lo : lo + len(block)] = ok.sum(axis=1)
        for m, v in clean.items():
            first[m][lo : lo + len(block)] = v.sum(axis=2)
        for a, b in pairs:
            second[(a, b)][lo : lo + len(block)] = clean[a] @ clean[b].transpose(0, 2, 1)
    starts = np.searchsorted(group[rows], np.arange(groups))

    def per_group(x: FloatArray) -> FloatArray:
        return np.add.reduceat(x, starts, axis=0) if len(x) else np.zeros((0, *x.shape[1:]))

    counts = per_group(n)
    sums = {m: per_group(s) for m, s in first.items()}
    products = {k: per_group(s) for k, s in second.items()}
    return [
        Signature(int(counts[g]), {m: s[g] for m, s in sums.items()}, {k: s[g] for k, s in products.items()})
        for g in range(groups)
    ]


#: windows per block in :func:`_window_signatures`
_BLOCK = 4096


def signatures(
    data: HARDataset | Windows,
    by: By = "session",
    *,
    placements: Iterable[str] | None = None,
    modalities: Sequence[str] = ("acc", "gyro"),
    samples: Samples = "all",
) -> dict[Key, Signature]:
    """The :class:`Signature` of every (group, placement).

    Args:
        data: A dataset or windows.
        by: Group by session, subject or dataset.
        placements: Placements to describe (default: every placement with one of ``modalities``).
        modalities: Modalities to use, the first giving the direction of the mean (gravity). The magnetometer is
            left out by default: the Earth's field points differently in different places.
        samples: ``"all"`` (default): every sample (or window). ``"labelled"``: only those with a label, when a group
            has any. Recordings often include set-up periods (the device in the hand, put on, taken off) that would
            mislead the estimate, but labels are only for training (reference) data: a rotation applied to test
            data must not depend on its annotations.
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
    names, group = np.unique(np.asarray(groups), return_inverse=True)
    keep = np.ones(len(group), dtype=bool)
    if samples == "labelled":
        labelled = data.y != ""
        keep = labelled | ~(np.bincount(group, labelled, len(names)) > 0)[group]  # the labelled windows, if any
    per_placement = {p: _window_signatures(data.X, cols, group, keep, len(names)) for p, cols in columns.items()}
    return {(g, p): sigs[k] for k, g in enumerate(names.tolist()) for p, sigs in per_placement.items()}


def _distance(ref: Moments, target: Moments, r: FloatArray) -> float:
    direction = float(np.sum((ref[0] - r @ target[0]) ** 2))
    return direction + sum(float(np.sum((a - r @ b @ r.T) ** 2)) for a, b in zip(ref[1], target[1], strict=True))


def distance(reference: Signature, target: Signature, rotation: ArrayLike | None = None) -> float:
    """How unlike ``reference`` the ``target`` device is once turned by ``rotation`` (0: the same moments)."""
    r = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
    return _distance(reference.moments(), target.moments(), r)


def _quadratic(pairs: Sequence[tuple[Moments, Moments]]) -> tuple[FloatArray, FloatArray, FloatArray]:
    """``(c, g, K)`` with ``_distance(ref, target, R) == c - 2 g·r - 2 rᵀ K r`` for every rotation (``r = R.ravel()``).

    One row per pair ``(ref, target)``. Turning keeps lengths (``|R b| = |b|``, ``|R B Rᵀ| = |B|``), so each squared
    difference is the two squared lengths less twice a cross term, and the cross terms are linear and quadratic in
    the entries of ``R``: ``aᵀ R b = vec(a bᵀ)·r`` and ``tr(Aᵀ R B Rᵀ) = rᵀ (A ⊗ B) r``.
    """
    a = np.array([ref[0] for ref, _ in pairs], dtype=np.float64).reshape(-1, 3)
    b = np.array([target[0] for _, target in pairs], dtype=np.float64).reshape(-1, 3)
    blocks = max((len(ref[1]) for ref, _ in pairs), default=0)
    # pairs of other placements may have fewer modalities: zero blocks add nothing
    ref_blocks, target_blocks = np.zeros((2, len(pairs), blocks, 3, 3))
    for i, (ref, target) in enumerate(pairs):
        ref_blocks[i, : len(ref[1])] = np.reshape(ref[1], (-1, 3, 3))
        target_blocks[i, : len(target[1])] = np.reshape(target[1], (-1, 3, 3))
    c = (
        (a * a).sum(axis=1)
        + (b * b).sum(axis=1)
        + (ref_blocks**2).sum(axis=(1, 2, 3))
        + (target_blocks**2).sum(axis=(1, 2, 3))
    )
    g = np.einsum("ni,nj->nij", a, b).reshape(-1, 9)
    K = np.einsum("nbij,nbkl->nikjl", ref_blocks, target_blocks).reshape(-1, 9, 9)
    return c, g, K


def _quadratic_value(c: FloatArray, g: FloatArray, K: FloatArray, R: FloatArray) -> FloatArray:
    """The distance of every pair ``(c, g, K)`` after turning by its rotation in ``R`` (``(n, 3, 3)``)."""
    r = R.reshape(-1, 9)
    out: FloatArray = c - 2 * np.einsum("ni,ni->n", g, r) - 2 * np.einsum("ni,nij,nj->n", r, K, r)
    return out


def _exp(w: FloatArray) -> FloatArray:
    """Rotation matrices of rotation vectors ``w`` (``(n, 3)``, radians), by Rodrigues' formula."""
    theta = np.linalg.norm(w, axis=1)
    k = w / np.where(theta > 0, theta, 1.0)[:, None]
    hat = np.zeros((len(w), 3, 3))
    hat[:, 0, 1], hat[:, 0, 2], hat[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    hat[:, 1, 0], hat[:, 2, 0], hat[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    out: FloatArray = np.eye(3) + np.sin(theta)[:, None, None] * hat + (1 - np.cos(theta))[:, None, None] * (hat @ hat)
    return out


def _nearest_rotations(R: FloatArray) -> FloatArray:
    """The proper rotation nearest to each matrix of ``R`` (removes the rounding of many small turns)."""
    u, _, vt = np.linalg.svd(R)
    d = np.sign(np.linalg.det(u @ vt))
    out: FloatArray = (u * np.stack([np.ones_like(d), np.ones_like(d), d], axis=1)[:, None, :]) @ vt
    return out


#: ``hat(e_k)``: the cross-product matrices of the three axes (``hat(w) = Σ w_k hat(e_k)``, ``hat(w) v = w × v``)
_HAT = np.array(
    [[[0, 0, 0], [0, 0, -1], [0, 1, 0]], [[0, 0, 1], [0, 0, 0], [-1, 0, 0]], [[0, -1, 0], [1, 0, 0], [0, 0, 0]]], float
)
#: iterations of :func:`_newton` (it usually stops after about ten)
_MAX_ITERATIONS = 100
#: :func:`_newton` stops once a step would lower the distance by less than this (far below its rounding)
_DECREASE_TOL = 1e-20


def _newton(
    c: FloatArray, g: FloatArray, K: FloatArray, R: FloatArray, value: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Minimise each distance ``c - 2 g·r - 2 rᵀ K r`` (see :func:`_quadratic`) over rotations, from ``R``, all at once.

    Newton's method on the rotation group: near ``R``, the distance of ``R exp(hat(w))`` is a quadratic in the rotation
    vector ``w`` with gradient ``∇`` and Hessian ``H`` (both analytic), and each step turns by the ``w`` that minimises
    it. Where ``H`` is not positive definite its eigenvalues are replaced by their absolute values (so the step still
    descends), and a backtracking line search keeps every step a decrease.

    Returns:
        The rotations and their distances.
    """
    sym = K + K.transpose(0, 2, 1)
    step = np.ones(len(R))
    active = np.arange(len(R))
    for _ in range(_MAX_ITERATIONS):
        Ra = R[active]
        r = Ra.reshape(-1, 9)
        m = Ra.transpose(0, 2, 1) @ (-2 * g[active] - 2 * np.einsum("nij,nj->ni", sym[active], r)).reshape(-1, 3, 3)
        grad = np.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], axis=1)
        jac = np.einsum("nij,kjl->nilk", Ra, _HAT).reshape(-1, 9, 3)  # column k: vec(R hat(e_k))
        hess = (m + m.transpose(0, 2, 1)) / 2 - np.trace(m, axis1=1, axis2=2)[:, None, None] * np.eye(3)
        hess -= 2 * jac.transpose(0, 2, 1) @ sym[active] @ jac
        eigenvalues, vectors = np.linalg.eigh(hess)
        scale = np.maximum(np.abs(eigenvalues), 1e-8)
        direction = -np.einsum("nij,nj->ni", vectors, np.einsum("nji,nj->ni", vectors, grad) / scale)
        slope = np.einsum("ni,ni->n", grad, direction)  # < 0: a descent direction
        turned = Ra @ _exp(step[active, None] * direction)
        new = _quadratic_value(c[active], g[active], K[active], turned)
        # Armijo: enough of a decrease (and a decrease at all, not a tie in the last digit)
        ok = (new < value[active]) & (new <= value[active] + 1e-4 * step[active] * slope)
        R[active[ok]], value[active[ok]] = turned[ok], new[ok]
        step[active] = np.where(ok, np.minimum(1.0, 2 * step[active]), step[active] / 4)
        done = (-slope < _DECREASE_TOL) | (step[active] < 1e-12)
        active = active[~done]
        if not len(active):
            break
    return R, value


def _estimate_rotations(
    pairs: Sequence[tuple[Moments, Moments]], rotations: Rotations = "any", starts: int = 3
) -> tuple[FloatArray, FloatArray]:
    """The rotation turning each target's moments most nearly into its reference's, and the distance left.

    Every pair is scored on the 24 cube rotations at once (the distance is a quadratic form in the rotation, see
    :func:`_quadratic`); with ``rotations="any"``, the best ``starts`` of them are refined together by Newton's method
    on the rotation group (:func:`_newton`), and each pair keeps its best result. Starting from several cube
    rotations guards against local minima.

    Returns:
        ``(R, d)``: rotations ``(n, 3, 3)`` and distances ``(n,)``.
    """
    if not pairs:
        return np.zeros((0, 3, 3)), np.zeros(0)
    c, g, K = _quadratic(pairs)
    cube = _CUBE.reshape(len(_CUBE), 9)
    scores = c[:, None] - 2 * g @ cube.T - 2 * np.einsum("ki,pij,kj->pk", cube, K, cube)
    rows = np.arange(len(c))
    best = scores.argmin(axis=1)
    if rotations == "cube" or starts < 1:
        return _CUBE[best].copy(), np.maximum(scores[rows, best], 0.0)  # a distance: no rounding below zero
    top = np.argsort(scores, axis=1, kind="stable")[:, :starts]  # the best cube rotation first
    pair = np.repeat(rows, top.shape[1])
    R, value = _CUBE[top.ravel()].copy(), scores[pair, top.ravel()]
    R, value = _newton(c[pair], g[pair], K[pair], R, value)
    R = _nearest_rotations(R)
    value = _quadratic_value(c[pair], g[pair], K[pair], R).reshape(-1, top.shape[1])
    pick = value.argmin(axis=1)
    # the expanded quadratic form can round a tiny distance below zero; a distance is never negative
    return R.reshape(-1, top.shape[1], 3, 3)[rows, pick], np.maximum(value[rows, pick], 0.0)


def estimate_rotation(
    reference: Signature, target: Signature, rotations: Rotations = "any", *, starts: int = 3
) -> tuple[FloatArray, float]:
    """The rotation that turns ``target`` most nearly into ``reference``, and the distance left.

    Each of the 24 rotations of :func:`cube_rotations` is tried; with ``rotations="any"`` the best ``starts`` of them
    are refined over all rotations (Newton's method on the rotation group). :func:`align` estimates every group's
    rotation in one batch, which is much faster than calling this for each.

    Raises:
        ValueError: If the two signatures do not describe the same modalities.
    """
    _check_modalities(reference, target)
    R, d = _estimate_rotations([(reference.moments(), target.moments())], rotations, starts)
    return R[0], float(d[0])


def _check_modalities(reference: Signature, target: Signature) -> None:
    if list(reference.second) != list(target.second):
        raise ValueError(f"Different modalities: {list(reference.first)} vs {list(target.first)}")


def _estimate_all(
    refs: Mapping[str, Signature], sigs: Mapping[Key, Signature], rotations: Rotations
) -> dict[Key, tuple[FloatArray, float]]:
    """:func:`estimate_rotation` of every (group, placement) against its placement's reference, in one batch."""
    keys = list(sigs)
    for k in keys:
        _check_modalities(refs[k[1]], sigs[k])
    ref_moments = {p: s.moments() for p, s in refs.items()}
    R, d = _estimate_rotations([(ref_moments[k[1]], sigs[k].moments()) for k in keys], rotations)
    return {k: (R[i], float(d[i])) for i, k in enumerate(keys)}


@dataclass(frozen=True)
class SessionLayout:
    """The sessions an alignment by session was estimated on, to check that it is applied to the same ones.

    Sessions are known by position (``"<subject>/<index>"``), so applying an alignment after sessions were split,
    dropped or reordered (``DropUnlabelled``, ``Interpolate``, ``Filter``) would turn each by another's rotation.
    Durations tell them apart.

    Attributes:
        seconds: ``"<subject>/<index>"`` -> the session's duration (of a dataset), or the start of its last window
            (of windows: a lower bound of its duration), in seconds.
        exact: Whether ``seconds`` are whole durations (a dataset) or lower bounds (windows).
        resolution: The duration of one sample, in seconds.
    """

    seconds: Mapping[str, float]
    exact: bool
    resolution: float

    @classmethod
    def of(cls, data: HARDataset | Windows) -> SessionLayout:
        """The layout of the sessions of a dataset, or of those windows come from."""
        if isinstance(data, HARDataset):
            durations = {f"{s.subject}/{i}": len(s) / data.fs for i, s in enumerate(data.sessions)}
            return cls(durations, exact=True, resolution=1 / data.fs)
        latest: dict[str, float] = {}
        for key, start in zip(_groups(data, "session"), data.start.tolist(), strict=True):
            latest[key] = max(latest.get(key, -math.inf), start)
        return cls(latest, exact=False, resolution=1 / data.fs)

    def mismatch(self, other: SessionLayout) -> str | None:
        """How ``other`` shows different sessions from these, or None when they can be the same."""
        if self.exact and other.exact and len(self.seconds) != len(other.seconds):
            return f"{len(self.seconds)} sessions then, {len(other.seconds)} now"
        tolerance = 1.5 * max(self.resolution, other.resolution)  # resampling changes a length by under a sample
        for key, now in other.seconds.items():
            then = self.seconds.get(key)
            if then is None or not (self.exact or other.exact):
                continue  # a missing session is reported as a missing rotation; two sets of windows tell nothing
            if (self.exact and other.exact and abs(then - now) > tolerance) or (
                now > then + tolerance if self.exact else then > now + tolerance
            ):
                return f"session {key!r}: {_seen(then, self.exact)} then, {_seen(now, other.exact)} now"
        return None


def _seen(seconds: float, exact: bool) -> str:
    """What a layout knows of a session: its length, or (from windows) where its last window starts."""
    return f"{seconds:.2f} s long" if exact else f"a window starting at {seconds:.2f} s"


@dataclass(frozen=True)
class Alignment:
    """A rotation per (group, placement): from :func:`align` (or :meth:`random`), applied with :meth:`apply`.

    Attributes:
        by: What the groups are: sessions, subjects or datasets.
        rotations: ``(group, placement)`` -> 3 x 3 rotation.
        samples: ``(group, placement)`` -> number of samples the rotation was estimated from.
        before: Distance to the reference before turning (see :func:`distance`).
        after: Distance after.
        layout: With ``by="session"``, the sessions the rotations were estimated on; :meth:`apply` refuses data
            whose sessions differ (None: not checked, as for :meth:`random`).
    """

    by: By
    rotations: Mapping[Key, FloatArray]
    samples: Mapping[Key, int] = field(default_factory=dict)
    before: Mapping[Key, float] = field(default_factory=dict)
    after: Mapping[Key, float] = field(default_factory=dict)
    layout: SessionLayout | None = None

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
            ValueError: If a group of ``data`` has no rotation, or (by session) its sessions are not those the
                rotations were estimated on.
        """
        if self.layout is not None and self.by == "session":
            problem = self.layout.mismatch(SessionLayout.of(data))
            if problem is not None:
                raise ValueError(
                    f"This alignment was estimated on other sessions ({problem}). Sessions are matched by position "
                    "(<subject>/<index>), so splitting or dropping sessions after aligning (DropUnlabelled, "
                    "Interpolate, Filter) would turn them by another session's rotation: align the data as it is now"
                )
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
    """The signature of every placement of the reference, from its ``samples``."""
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
        samples: Which of the ``reference``'s samples describe its frame: ``"labelled"`` ones (the default, when it
            has any: set-up periods would mislead it) or ``"all"`` (see :func:`signatures`). The target's rotations
            always come from all its samples, so they never depend on its labels, which test data would not have;
            without a reference (the target's own shared frame), every sample is used and ``samples`` has no effect.
        iterations: Rounds of re-estimating the shared frame (without ``reference``).

    Returns:
        An :class:`Alignment`; ``alignment.apply(target)`` turns the devices. With ``by="session"`` it records the
        sessions' layout and refuses to turn data whose sessions differ (split or dropped since).

    Raises:
        ValueError: If the reference lacks a placement of the target.

    Example:
        >>> alignment = align(target_windows, source_windows, by="dataset")
        >>> aligned = alignment.apply(target_windows)
    """
    sigs = signatures(target, by, placements=placements, modalities=modalities, samples="all")
    used = sorted({p for _, p in sigs})
    found: dict[Key, tuple[FloatArray, float]] = {}
    if reference is not None:
        refs = _reference(reference, used, modalities, samples)
        absent = [p for p in used if p not in refs]
        if absent:
            raise ValueError(f"The reference has no {absent}")
        found = _estimate_all(refs, sigs, rotations)
    else:
        refs = {p: max((s for k, s in sigs.items() if k[1] == p), key=lambda s: s.n) for p in used}
        for _ in range(max(iterations, 1)):
            found = _nearest_to_worn(_estimate_all(refs, sigs, rotations), sigs, rotations)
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
        layout=SessionLayout.of(target) if by == "session" else None,
    )
