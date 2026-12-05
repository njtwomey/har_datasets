"""Flow steps: small, frozen, serialisable ``HARDataset -> HARDataset`` transformations.

Steps by purpose:

* channels: ``Select``, ``Exclude``, ``Rename``, ``Union`` (branches whose channels are concatenated)
* sessions and labels: ``Filter`` (subjects, metadata, minimum duration), ``Relabel``, ``Trim``, ``DropUnlabelled``
* cleaning: ``Interpolate``, ``Clip``, ``MedianFilter``
* resampling and filtering: ``Resample``, ``Lowpass``, ``Highpass``, ``Bandpass``, ``Detrend``
* scaling: ``Normalise`` (per session or subject)
* derived signals: ``SeparateGravity``, ``AddMagnitude``, ``AddJerk``, ``VerticalHorizontal``, ``AddTilt``
* anything else: ``Apply`` (any importable function)

Each step wraps a function from :mod:`har_datasets.transforms` with its parameters as data, which is what
makes flows configurable, comparable and cacheable. Add your own by subclassing :class:`Step` with a unique
``kind`` literal (and, to use it inside a :class:`~har_datasets.flows.Flow` loaded from JSON, by adding it to
:data:`AnyStep`).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from har_datasets.core.cache import derive
from har_datasets.core.component import import_target
from har_datasets.core.dataset import HARDataset
from har_datasets.core.info import ChannelSpec
from har_datasets.transforms import cleaning, derived, filters, orientation
from har_datasets.transforms.normalise import normalise as normalise_channels
from har_datasets.transforms.resample import resample


class Step(BaseModel):
    """Base class: a frozen, serialisable ``HARDataset -> HARDataset`` transformation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def __call__(self, ds: HARDataset) -> HARDataset:  # pragma: no cover - abstract
        """Apply the step."""
        raise NotImplementedError

    def apply(self, ds: HARDataset) -> HARDataset:
        """Apply the step and derive the output's fingerprint from the input's (see :mod:`~har_datasets.core.cache`)."""
        out = self(ds)
        return out.with_fingerprint(derive(ds.fingerprint, self) if ds.fingerprint else None)


class Select(Step):
    """Keep channels by name, site, placement, modality and/or axis (criteria are combined with AND)."""

    kind: Literal["select"] = "select"
    sites: list[str] | None = None
    placements: list[str] | None = None
    modalities: list[str] | None = None
    axes: list[str] | None = None
    channels: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return ds.select(
            self.channels, sites=self.sites, placements=self.placements, modalities=self.modalities, axes=self.axes
        )


class Filter(Step):
    """Keep sessions by subject or session metadata (e.g. ``{"scenario": "ideal"}``)."""

    kind: Literal["filter"] = "filter"
    subjects: list[str] | None = None
    where: dict[str, str | list[str]] | None = None
    min_duration: float | None = Field(None, description="Drop sessions shorter than this many seconds")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        if self.subjects is not None or self.where is not None:
            ds = ds.filter(subjects=self.subjects, where=self.where)
        return cleaning.min_duration(ds, self.min_duration) if self.min_duration else ds


class Relabel(Step):
    """``"coarse"`` or an explicit mapping (missing classes are kept; null drops)."""

    kind: Literal["relabel"] = "relabel"
    mapping: Literal["coarse"] | dict[str, str | None] = "coarse"
    classes: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        ds = ds.relabel(self.mapping)
        return ds.filter(classes=[c for c in self.classes if c in ds.classes]) if self.classes else ds


class Resample(Step):
    """Resample to ``fs`` Hz (see :func:`~har_datasets.transforms.resample.resample`)."""

    kind: Literal["resample"] = "resample"
    fs: float = Field(gt=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return resample(ds, self.fs)


class Bandpass(Step):
    """Butterworth filter; ``low``/``high`` in Hz (either may be omitted)."""

    kind: Literal["bandpass"] = "bandpass"
    low: float | None = None
    high: float | None = None
    order: int = 4
    modalities: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        if self.low and self.high:
            return filters.filter_signal(ds, (self.low, self.high), "bandpass", self.order, self.modalities)
        if self.high:
            return filters.filter_signal(ds, self.high, "low", self.order, self.modalities)
        if self.low:
            return filters.filter_signal(ds, self.low, "high", self.order, self.modalities)
        return ds


class Lowpass(Step):
    """Zero-phase Butterworth low-pass (noise removal)."""

    kind: Literal["lowpass"] = "lowpass"
    cutoff: float = Field(gt=0, description="Cutoff in Hz")
    order: int = 4
    modalities: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return filters.filter_signal(ds, self.cutoff, "low", self.order, self.modalities)


class Highpass(Step):
    """Zero-phase Butterworth high-pass (drift / gravity removal)."""

    kind: Literal["highpass"] = "highpass"
    cutoff: float = Field(gt=0, description="Cutoff in Hz")
    order: int = 4
    modalities: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return filters.filter_signal(ds, self.cutoff, "high", self.order, self.modalities)


class MedianFilter(Step):
    """Running median over ``kernel`` seconds (spike removal)."""

    kind: Literal["median_filter"] = "median_filter"
    kernel: float = Field(0.1, gt=0)
    modalities: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return filters.median_filter(ds, self.kernel, self.modalities)


class Detrend(Step):
    """Remove each session's mean (``constant``) or linear trend (``linear``) per channel."""

    kind: Literal["detrend"] = "detrend"
    type: Literal["constant", "linear"] = "linear"
    modalities: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return filters.detrend(ds, self.type, self.modalities)


class Exclude(Step):
    """Drop channels matching all given criteria (the complement of :class:`Select`)."""

    kind: Literal["exclude"] = "exclude"
    sites: list[str] | None = None
    placements: list[str] | None = None
    modalities: list[str] | None = None
    axes: list[str] | None = None
    channels: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        criteria = {"site": self.sites, "placement": self.placements, "modality": self.modalities, "axis": self.axes}

        def matches(i: int) -> bool:
            c = ds.channels[i]
            if self.channels is not None and c.name not in self.channels:
                return False
            return all(v is None or getattr(c, k) in v for k, v in criteria.items())

        if all(v is None for v in criteria.values()) and self.channels is None:
            return ds
        keep = [c.name for i, c in enumerate(ds.channels) if not matches(i)]
        return ds.select(keep)


class Rename(Step):
    """Rename channels, e.g. ``{"hip_right.acc.x": "waist.acc.x"}`` (units are kept)."""

    kind: Literal["rename"] = "rename"
    mapping: dict[str, str]

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        unknown = sorted(set(self.mapping) - set(ds.channel_names))
        if unknown:
            raise KeyError(f"Unknown channels {unknown}")
        channels = []
        for c in ds.channels:
            placement, modality, axis = self.mapping.get(c.name, c.name).split(".")
            channels.append(ChannelSpec(placement=placement, modality=modality, axis=axis, unit=c.unit))
        names = [c.name for c in channels]
        if len(set(names)) != len(names):
            raise ValueError("Rename produced duplicate channel names")
        return replace(ds, channels=tuple(channels))


class Interpolate(Step):
    """Fill non-finite gaps up to ``max_gap`` seconds; split sessions at longer gaps."""

    kind: Literal["interpolate"] = "interpolate"
    max_gap: float = Field(1.0, ge=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return cleaning.interpolate_missing(ds, self.max_gap)


class Clip(Step):
    """Clip values, e.g. to a common sensor range (``low=-78.5, high=78.5`` for ±8 g)."""

    kind: Literal["clip"] = "clip"
    low: float | None = None
    high: float | None = None
    modalities: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return cleaning.clip(ds, self.low, self.high, self.modalities)


class Trim(Step):
    """Drop ``start`` / ``end`` seconds from every session (device handling at the edges)."""

    kind: Literal["trim"] = "trim"
    start: float = Field(0.0, ge=0)
    end: float = Field(0.0, ge=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return cleaning.trim(ds, self.start, self.end)


class DropUnlabelled(Step):
    """Cut out unlabelled stretches longer than ``max_gap`` seconds, splitting sessions around them."""

    kind: Literal["drop_unlabelled"] = "drop_unlabelled"
    max_gap: float = Field(0.0, ge=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return cleaning.drop_unlabelled(ds, self.max_gap)


class Normalise(Step):
    """Per-session or per-subject normalisation (``zscore``, ``robust`` or ``minmax``)."""

    kind: Literal["normalise"] = "normalise"
    method: Literal["zscore", "robust", "minmax"] = "zscore"
    scope: Literal["session", "subject"] = "session"
    modalities: list[str] | None = None

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return normalise_channels(ds, self.method, self.scope, self.modalities)


class VerticalHorizontal(Step):
    """Add gravity-aligned ``vertical`` / ``horizontal`` acceleration (orientation invariant about gravity)."""

    kind: Literal["vertical_horizontal"] = "vertical_horizontal"
    modalities: list[str] = ["acc"]
    cutoff: float = 0.3
    keep: bool = True

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return orientation.vertical_horizontal(ds, self.modalities, self.cutoff, self.keep)


class AddTilt(Step):
    """Add pitch / roll angles of each accelerometer (``<placement>.tilt.{pitch,roll}``)."""

    kind: Literal["add_tilt"] = "add_tilt"
    modalities: list[str] = ["acc"]
    cutoff: float = 0.3

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return orientation.add_tilt(ds, self.modalities, self.cutoff)


class Apply(Step):
    """Call any importable ``function(ds, **params) -> HARDataset``: the escape hatch for custom preprocessing.

    The cache key covers the import path, ``params`` and ``version``. The function's code is not hashed, so bump
    ``version`` whenever its behaviour changes.

    Example::

        Apply(function="my_project.preprocessing:remove_spikes", params={"threshold": 6.0})
    """

    kind: Literal["apply"] = "apply"
    function: str
    params: dict[str, JsonValue] = Field(default_factory=dict)
    version: str = "1"

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        out = import_target(self.function)(ds, **self.params)
        if not isinstance(out, HARDataset):
            raise TypeError(f"{self.function} returned {type(out).__name__}, expected HARDataset")
        return out


class SeparateGravity(Step):
    """Split accelerometers into body and gravity components (see :func:`~har_datasets.transforms.separate_gravity`)."""

    kind: Literal["separate_gravity"] = "separate_gravity"
    cutoff: float = 0.3
    order: int = 3

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return filters.separate_gravity(ds, self.cutoff, self.order)


class AddMagnitude(Step):
    """Append vector-norm channels for tri-axial sensors (``order`` 2 = Euclidean, 1, or ``"inf"``)."""

    kind: Literal["add_magnitude"] = "add_magnitude"
    modalities: list[str] = ["acc", "gyro"]
    order: float | Literal["inf"] = 2.0

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return derived.add_magnitude(ds, self.modalities, order=self.order)


class AddJerk(Step):
    """Append first-difference (jerk) channels for the given modalities."""

    kind: Literal["add_jerk"] = "add_jerk"
    modalities: list[str] = ["acc"]

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return derived.add_jerk(ds, self.modalities)


class Union(Step):
    """Run several branches on the same input and concatenate their channels.

    Every branch starts from the same dataset; their outputs must share sampling rate and session lengths
    (so do any resampling before the union). Channel names must not collide across branches.

    Example: raw gyroscope alongside body/gravity-separated accelerometer::

        Union(branches=[[Select(modalities=["gyro"])], [Select(modalities=["acc"]), SeparateGravity()]])
    """

    kind: Literal["union"] = "union"
    branches: list[list[AnyStep]]

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply each branch and concatenate the resulting channels."""
        outs = []
        for branch in self.branches:
            out = ds
            for step in branch:
                out = step.apply(out)
            outs.append(out)
        return concat_channels(outs)


def concat_channels(datasets: list[HARDataset]) -> HARDataset:
    """Concatenate the channels of datasets derived from the same sessions.

    Raises:
        ValueError: If sampling rates, session counts/lengths or channel names are incompatible.
    """
    first = datasets[0]
    for d in datasets[1:]:
        if d.fs != first.fs or len(d.sessions) != len(first.sessions):
            raise ValueError("Union branches must keep the same sampling rate and sessions")
        if any(len(a) != len(b) for a, b in zip(d.sessions, first.sessions, strict=True)):
            raise ValueError("Union branches produced sessions of different lengths")
    channels = tuple(c for d in datasets for c in d.channels)
    names = [c.name for c in channels]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"Union branches produce duplicate channels {dupes}")
    sessions = tuple(
        replace(s, data=np.concatenate([d.sessions[i].data for d in datasets], axis=1))
        for i, s in enumerate(first.sessions)
    )
    return replace(first, channels=channels, sessions=sessions)


type AnyStep = Annotated[
    Select
    | Exclude
    | Rename
    | Filter
    | Relabel
    | Resample
    | Interpolate
    | Clip
    | Trim
    | DropUnlabelled
    | Bandpass
    | Lowpass
    | Highpass
    | MedianFilter
    | Detrend
    | Normalise
    | SeparateGravity
    | AddMagnitude
    | AddJerk
    | VerticalHorizontal
    | AddTilt
    | Union
    | Apply,
    Field(discriminator="kind"),
]


Union.model_rebuild()
