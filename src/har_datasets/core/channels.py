"""Vectors among channels: the x/y/z (or dx/dy/dz) channels of one sensor, found from channel names.

A channel is named ``<placement>.<modality>.<axis>`` (:class:`~har_datasets.core.info.ChannelSpec`), and its
*sensor* is ``<placement>.<modality>``. Whatever treats a sensor's axes together (vector norms, rotations, gravity
projections, correlations within a sensor) finds them with :func:`find_vectors` or :func:`complete_vectors`::

    >>> names = ["wrist.acc.x", "wrist.acc.y", "wrist.acc.z", "wrist.gyro.x", "chest.ecg.lead1"]
    >>> [(v.sensor, v.indices) for v in complete_vectors(names)]
    [('wrist.acc', [0, 1, 2])]
    >>> [(v.sensor, v.missing) for v in find_vectors(names) if not v.complete]
    [('wrist.gyro', ['y', 'z'])]
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

#: the axes of a tri-axial sensor
XYZ: tuple[str, str, str] = ("x", "y", "z")
#: axis names that make a vector: the signal and its time derivative (``AddJerk``)
VECTOR_AXES: tuple[tuple[str, str, str], ...] = (XYZ, ("dx", "dy", "dz"))


def split_channel(name: str) -> tuple[str, str]:
    """``(sensor, axis)`` of a channel name; a name without a dot is a sensor of its own, with no axis (``""``).

    Example:
        >>> split_channel("wrist_right.acc.x"), split_channel("hr")
        (('wrist_right.acc', 'x'), ('hr', ''))
    """
    sensor, dot, axis = name.rpartition(".")
    return (sensor, axis) if dot else (name, "")


@dataclass(frozen=True)
class Vector:
    """The channels of one sensor whose axes make a vector (``x/y/z``, say), complete or not.

    Attributes:
        sensor: ``<placement>.<modality>``.
        axes: The axis names, in order.
        columns: The channel index of each axis, None where the sensor lacks that axis.
    """

    sensor: str
    axes: tuple[str, ...]
    columns: tuple[int | None, ...]

    @property
    def placement(self) -> str:
        """The sensor's placement (``wrist`` of ``wrist.acc``)."""
        return self.sensor.partition(".")[0]

    @property
    def modality(self) -> str:
        """The sensor's modality (``acc`` of ``wrist.acc``)."""
        return self.sensor.partition(".")[2]

    @property
    def complete(self) -> bool:
        """Whether the sensor has every axis."""
        return all(c is not None for c in self.columns)

    @property
    def missing(self) -> list[str]:
        """The axes the sensor lacks."""
        return [a for a, c in zip(self.axes, self.columns, strict=True) if c is None]

    @property
    def indices(self) -> list[int]:
        """The channel index of each axis, in axis order.

        Raises:
            ValueError: If an axis is missing.
        """
        if not self.complete:
            raise ValueError(f"{self.sensor} lacks axes {self.missing}")
        return [c for c in self.columns if c is not None]


def find_vectors(names: Iterable[str], axes: Sequence[tuple[str, ...]] = (XYZ,)) -> list[Vector]:
    """Every sensor's vectors among channels named ``names``, complete or not, by first appearance.

    Args:
        names: Channel names (``<placement>.<modality>.<axis>``).
        axes: The sets of axis names that make a vector (default x/y/z; :data:`VECTOR_AXES` adds dx/dy/dz).

    Returns:
        One :class:`Vector` per sensor and set of axes that has any of them, in the order of the first of its
        channels. When two channels share a name, the later one counts.
    """
    found: dict[tuple[str, tuple[str, ...]], dict[str, int]] = {}
    for i, name in enumerate(names):
        sensor, axis = split_channel(name)
        for group in axes:
            if axis in group:
                found.setdefault((sensor, tuple(group)), {})[axis] = i
    return [Vector(sensor, group, tuple(columns.get(a) for a in group)) for (sensor, group), columns in found.items()]


def complete_vectors(
    names: Iterable[str], modalities: Iterable[str] | None = None, axes: Sequence[tuple[str, ...]] = (XYZ,)
) -> list[Vector]:
    """The complete vectors of :func:`find_vectors` (of ``modalities`` only, if given), by first appearance."""
    wanted = None if modalities is None else set(modalities)
    return [v for v in find_vectors(names, axes) if v.complete and (wanted is None or v.modality in wanted)]
