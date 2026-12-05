"""Norm-based features: per-channel Lp norms over time, and vector norms across a sensor's axes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from har_datasets.core.types import FloatArray
from har_datasets.features.base import PerChannelFeatures, WindowFeatures

Order = float | str


def _order_name(p: Order) -> str:
    return "inf" if p in {"inf", np.inf} else f"{float(p):g}"


def _as_order(p: Order) -> float:
    return np.inf if p in {"inf", np.inf} else float(p)


def lp_norm(x: FloatArray, p: Order, axis: int = -1) -> FloatArray:
    """Length-normalised Lp norm: ``(mean |x|^p)^(1/p)``, or ``max |x|`` for ``p=inf``.

    Args:
        x: Input array.
        p: Order (``1``, ``2``, ..., or ``"inf"``).
        axis: Axis to reduce.

    Returns:
        The norms.
    """
    q = _as_order(p)
    a = np.abs(x)
    out: FloatArray = a.max(axis=axis) if np.isinf(q) else (a**q).mean(axis=axis) ** (1.0 / q)
    return out


class NormFeatures(PerChannelFeatures):
    """Per-channel Lp norms over each window (length-normalised, so window-size invariant) and log energy.

    Args:
        orders: Norm orders, e.g. ``(1, 2, "inf")``. Order 1 is the mean absolute value, 2 the RMS.
        channel_names: Optional channel names used in :meth:`get_feature_names_out`.
    """

    def __init__(self, orders: Sequence[Order] = (1, 2, 4, "inf"), channel_names: Sequence[str] | None = None) -> None:
        self.orders = orders
        self.channel_names = channel_names

    def _per_channel(self, X: FloatArray) -> FloatArray:
        feats = [lp_norm(X, p) for p in self.orders]
        feats.append(np.log1p((X**2).mean(axis=2)))
        return np.stack(feats, axis=2)

    def _statistic_names(self) -> list[str]:
        return [*(f"l{_order_name(p)}_norm" for p in self.orders), "log_energy"]


class SensorNormFeatures(WindowFeatures):
    """Summary statistics of the per-sample vector norm of each tri-axial sensor.

    The vector norm across x/y/z is orientation invariant, which helps when devices are worn in
    different orientations. Sensors are found from channel names ``<placement>.<modality>.<axis>``.

    Args:
        channel_names: Channel names (required).
        orders: Vector norm orders across axes (``2`` = Euclidean magnitude, ``1``, ``"inf"``).
        statistics: Statistics of the norm signal: any of ``mean, std, min, max, median, range``.
    """

    STATS = ("mean", "std", "min", "max", "median", "range")

    def __init__(
        self,
        channel_names: Sequence[str] | None = None,
        orders: Sequence[Order] = (2,),
        statistics: Sequence[str] = ("mean", "std", "min", "max", "median", "range"),
    ) -> None:
        self.channel_names = channel_names
        self.orders = orders
        self.statistics = statistics

    def _sensors(self) -> dict[str, list[int]]:
        if self.channel_names is None:
            raise ValueError("SensorNormFeatures requires channel_names")
        groups: dict[str, dict[str, int]] = {}
        for i, name in enumerate(self.channel_names):
            sensor, _, axis = name.rpartition(".")
            if axis in {"x", "y", "z"}:
                groups.setdefault(sensor, {})[axis] = i
        return {s: [g[a] for a in "xyz"] for s, g in groups.items() if len(g) == 3}

    def _compute(self, X: FloatArray) -> FloatArray:
        out = []
        for idx in self._sensors().values():
            for p in self.orders:
                q = _as_order(p)
                v = np.abs(X[:, idx, :]).max(axis=1) if np.isinf(q) else np.linalg.norm(X[:, idx, :], ord=q, axis=1)
                stats = {
                    "mean": v.mean(axis=1), "std": v.std(axis=1), "min": v.min(axis=1), "max": v.max(axis=1),
                    "median": np.median(v, axis=1), "range": v.max(axis=1) - v.min(axis=1),
                }  # fmt: skip
                out += [stats[s] for s in self.statistics]
        return np.stack(out, axis=1) if out else np.zeros((X.shape[0], 0))

    def _feature_names(self) -> list[str]:
        return [
            f"{sensor}.norm{_order_name(p)}__{s}"
            for sensor in self._sensors()
            for p in self.orders
            for s in self.statistics
        ]
