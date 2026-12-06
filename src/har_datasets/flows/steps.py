"""Flow steps: small, frozen, serialisable ``HARDataset -> HARDataset`` transformations.

Steps by purpose:

* channels: ``Select``, ``Exclude``, ``Rename``, ``Union`` (branches whose channels are concatenated)
* sessions and labels: ``Filter`` (subjects, metadata, minimum duration), ``Relabel``, ``Trim``, ``DropUnlabelled``
* tasks: ``Task`` (make another label track, such as the room, the target: what windows and label steps use)
* cleaning: ``Interpolate``, ``Clip``, ``MedianFilter``
* resampling and filtering: ``Resample``, ``Lowpass``, ``Highpass``, ``Bandpass``, ``Detrend``
* scaling: ``Normalise`` (per session or subject)
* derived signals: ``SeparateGravity``, ``AddMagnitude``, ``AddJerk``, ``VerticalHorizontal``, ``AddTilt``
* orientation: ``Rotate``, ``RandomRotation``, ``Align`` (every sensor of a device turned together)
* anything else: ``Apply`` (any importable function)

Channel names
-------------

Every channel is named ``<placement>.<modality>.<axis>``, e.g. ``wrist_right.acc.x`` (see
:class:`~har_datasets.core.info.ChannelSpec`). Each step's docstring says under *Channels* what it does to them:

* **keeps the names** and changes the values: ``Resample``, the filters, ``Normalise``, ``Clip``, ... A name says
  what the signal is; how it was processed is recorded in the flow, which is kept with the windows;
* **keeps or drops channels**: ``Select``, ``Exclude``;
* **adds axes** to a sensor: ``AddMagnitude`` (``wrist.acc.norm``), ``AddJerk`` (``wrist.acc.dx``),
  ``VerticalHorizontal`` (``wrist.acc.vertical``, ``wrist.acc.horizontal``);
* **adds or replaces modalities**: ``SeparateGravity`` (``wrist.acc.x`` -> ``wrist.acc_body.x``,
  ``wrist.acc_grav.x``), ``AddTilt`` (``wrist.tilt.pitch``, ``wrist.tilt.roll``);
* **renames**: ``Rename``.

The steps that change values in place (the filters, ``Normalise``, ``Clip``) take ``into`` to write their output
to new channels instead, keeping the input: ``Lowpass(cutoff=1, modalities=["acc"], into="acc_lp")`` keeps
``wrist.acc.x`` and adds ``wrist.acc_lp.x``; ``into="{modality}_lp"`` names each channel after its own
modality. A modality is one of the vocabulary's (:data:`~har_datasets.core.vocabulary.MODALITIES`) or one of them
followed by ``_<suffix>``, like ``acc_lp``. :meth:`Flow.trace <har_datasets.flows.Flow.trace>` lists what every step
of a flow adds and removes.

Each step wraps a function from :mod:`har_datasets.transforms` with its parameters as data, which is what
makes flows configurable, comparable and cacheable. Add your own by subclassing :class:`Step` with a unique
``kind`` literal (and, to use it inside a :class:`~har_datasets.flows.Flow` loaded from JSON, by adding it to
:data:`AnyStep`).
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from har_datasets.core.cache import derive
from har_datasets.core.component import import_target
from har_datasets.core.dataset import HARDataset
from har_datasets.core.info import ChannelSpec
from har_datasets.core.vocabulary import base_modality
from har_datasets.transforms import cleaning, derived, filters, orientation
from har_datasets.transforms.normalise import normalise as normalise_channels
from har_datasets.transforms.resample import resample


class Step(BaseModel):
    """Base class: a frozen, serialisable ``HARDataset -> HARDataset`` transformation."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    #: fields left out of the step's JSON (and so of its cache keys) while they hold their default
    OMIT_DEFAULT: ClassVar[tuple[str, ...]] = ()

    @model_serializer(mode="wrap")
    def _compact(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Leave out ``OMIT_DEFAULT`` fields at their default, so adding an option never changes existing keys."""
        data: dict[str, Any] = handler(self)
        for name in self.OMIT_DEFAULT:
            if getattr(self, name) == type(self).model_fields[name].default:
                data.pop(name, None)
        return data

    def __call__(self, ds: HARDataset) -> HARDataset:  # pragma: no cover - abstract
        """Apply the step."""
        raise NotImplementedError

    def apply(self, ds: HARDataset) -> HARDataset:
        """Apply the step and derive the output's fingerprint from the input's (see :mod:`~har_datasets.core.cache`)."""
        out = self(ds)
        return out.with_fingerprint(derive(ds.fingerprint, self) if ds.fingerprint else None)


#: what ``into`` does, for the steps that take it
INTO = (
    'Write the output to new channels of this modality and keep the input, e.g. "acc_lp"; "{modality}" stands for '
    "each input channel's own modality"
)


def copy_channels(ds: HARDataset, modalities: list[str] | None, into: str) -> HARDataset:
    """The channels of ``modalities`` (all if None), renamed to modality ``into`` (``{modality}``: their own).

    Binary channels (on/off sensors) are left out unless their modality is named, as the value steps leave them
    alone.

    Raises:
        ValueError: If no channel matches, or ``into`` is not a valid modality.
    """
    picked = [c for c in ds.channels if (c.kind != "binary" if modalities is None else c.modality in modalities)]
    if not picked:
        raise ValueError(f"No channels of modalities {modalities} to write into {into!r}")
    for name in {into.format(modality=c.modality) for c in picked}:
        if base_modality(name) is None:
            raise ValueError(
                f"into={into!r} names the modality {name!r}: use a known modality followed by _<suffix> (e.g. acc_lp)"
            )
    channels = tuple(
        ChannelSpec(placement=c.placement, modality=into.format(modality=c.modality), axis=c.axis, unit=c.unit)
        for c in picked
    )
    return replace(ds.select([c.name for c in picked]), channels=channels)


class ValueStep(Step):
    """A step that changes channel values: in place, or with ``into`` into new channels next to the input."""

    OMIT_DEFAULT = ("into",)
    if TYPE_CHECKING:  # declared by each subclass, so the fields keep their place (and fingerprints) in its JSON
        modalities: list[str] | None
        into: str | None

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:  # pragma: no cover - abstract
        """The transformed dataset, changing only channels of ``modalities`` (all if None)."""
        raise NotImplementedError

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step in place, or to copies of the channels named by ``into``."""
        if self.into is None:
            return self.values(ds, self.modalities)
        return concat_channels([ds, self.values(copy_channels(ds, self.modalities, self.into), None)])


class Select(Step):
    """Keep channels by name, site, placement, modality and/or axis (criteria are combined with AND).

    Channels: kept or dropped, names unchanged. ``Select(sites=["wrist"], modalities=["acc"])`` keeps
    ``wrist_right.acc.{x,y,z}`` (a site matches every side: ``wrist_left``, ``wrist_right``, ...).
    """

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
    """Keep sessions by subject or session metadata (e.g. ``{"scenario": "ideal"}``).

    Channels: unchanged (sessions are dropped).
    """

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
    """Map activity labels: ``"coarse"`` or an explicit mapping (missing classes are kept; null drops).

    Channels: unchanged. Labels have names too: each dataset maps its native labels to the activity vocabulary
    (``arms_frontal_elevation``, ...), and ``"coarse"`` maps those to groups (``exercise``, ...).

    The labels mapped are the target's (the activity, unless a :class:`Task` step chose another), or those of
    ``task``: ``Relabel(task="location", mapping={"bed1": "bedroom", "bed2": "bedroom"})`` merges rooms and
    leaves the target as it was.
    """

    OMIT_DEFAULT = ("task",)
    kind: Literal["relabel"] = "relabel"
    mapping: Literal["coarse"] | dict[str, str | None] = "coarse"
    classes: list[str] | None = None
    task: str | None = Field(None, description="Map this task's labels (default: the target's, usually the activity)")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        target = ds.target
        if self.task is not None:
            ds = ds.task(self.task)
        ds = ds.relabel(self.mapping)
        ds = ds.filter(classes=[c for c in self.classes if c in ds.classes]) if self.classes else ds
        return ds.task(target)


class Task(Step):
    """Make another task the target: ``Task(name="location")`` for the room, next to the activity.

    For datasets with several label tracks (see :attr:`HARDataset.tasks <har_datasets.core.dataset.HARDataset.tasks>`).
    The target's labels are what :class:`Relabel`, :class:`DropUnlabelled` and windowing use: windows are labelled
    by every task, but ``y`` is the target's and only its unlabelled windows are dropped. The previous target is
    kept as another task (``Windows.task`` switches back). See :meth:`~har_datasets.core.dataset.HARDataset.task`.

    Channels: unchanged.
    """

    kind: Literal["task"] = "task"
    name: str = Field(description="The task to make the target, e.g. 'location' (or 'activity' to switch back)")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return ds.task(self.name)


class Resample(Step):
    """Resample to ``fs`` Hz (see :func:`~har_datasets.transforms.resample.resample`).

    Channels: unchanged.
    """

    kind: Literal["resample"] = "resample"
    fs: float = Field(gt=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return resample(ds, self.fs)


class Bandpass(ValueStep):
    """Butterworth filter; ``low``/``high`` in Hz (either may be omitted).

    Channels: unchanged, filtered in place; with ``into``, the filtered copies are added.
    ``Bandpass(low=0.5, high=3, modalities=["acc"], into="acc_band")``: ``wrist.acc.x`` -> ``wrist.acc.x``,
    ``wrist.acc_band.x``.
    """

    kind: Literal["bandpass"] = "bandpass"
    low: float | None = None
    high: float | None = None
    order: int = 4
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Filter the channels of ``modalities``."""
        if self.low and self.high:
            return filters.filter_signal(ds, (self.low, self.high), "bandpass", self.order, modalities)
        if self.high:
            return filters.filter_signal(ds, self.high, "low", self.order, modalities)
        if self.low:
            return filters.filter_signal(ds, self.low, "high", self.order, modalities)
        return ds


class Lowpass(ValueStep):
    """Zero-phase Butterworth low-pass (noise removal).

    Channels: unchanged, filtered in place; with ``into``, the filtered copies are added.
    ``Lowpass(cutoff=1, modalities=["acc"], into="acc_lp")``: ``wrist.acc.x`` -> ``wrist.acc.x``, ``wrist.acc_lp.x``.
    """

    kind: Literal["lowpass"] = "lowpass"
    cutoff: float = Field(gt=0, description="Cutoff in Hz")
    order: int = 4
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Filter the channels of ``modalities``."""
        return filters.filter_signal(ds, self.cutoff, "low", self.order, modalities)


class Highpass(ValueStep):
    """Zero-phase Butterworth high-pass (drift / gravity removal).

    Channels: unchanged, filtered in place, so a high-passed accelerometer is still ``acc``; with ``into``, the
    filtered copies are added. ``Highpass(cutoff=0.3, modalities=["acc"], into="acc_hp")``: ``wrist.acc.x`` ->
    ``wrist.acc.x``, ``wrist.acc_hp.x``.
    """

    kind: Literal["highpass"] = "highpass"
    cutoff: float = Field(gt=0, description="Cutoff in Hz")
    order: int = 4
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Filter the channels of ``modalities``."""
        return filters.filter_signal(ds, self.cutoff, "high", self.order, modalities)


class MedianFilter(ValueStep):
    """Running median over ``kernel`` seconds (spike removal).

    Channels: unchanged, filtered in place; with ``into`` (e.g. ``"{modality}_med"``), the filtered copies are added.
    """

    kind: Literal["median_filter"] = "median_filter"
    kernel: float = Field(0.1, gt=0)
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Filter the channels of ``modalities``."""
        return filters.median_filter(ds, self.kernel, modalities)


class Detrend(ValueStep):
    """Remove each session's mean (``constant``) or linear trend (``linear``) per channel.

    Channels: unchanged, detrended in place; with ``into``, the detrended copies are added.
    """

    kind: Literal["detrend"] = "detrend"
    type: Literal["constant", "linear"] = "linear"
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Detrend the channels of ``modalities``."""
        return filters.detrend(ds, self.type, modalities)


class Exclude(Step):
    """Drop channels matching all given criteria (the complement of :class:`Select`).

    Channels: dropped, names unchanged. ``Exclude(modalities=["mag"])`` drops every magnetometer.
    """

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
    """Rename channels, e.g. ``{"hip_right.acc.x": "waist.acc.x"}`` (units are kept).

    Channels: renamed as mapped; every new name must be valid (a known placement and modality) and unique.
    """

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
    """Fill non-finite gaps up to ``max_gap`` seconds; split sessions at longer gaps.

    Channels: unchanged.
    """

    kind: Literal["interpolate"] = "interpolate"
    max_gap: float = Field(1.0, ge=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return cleaning.interpolate_missing(ds, self.max_gap)


class Clip(ValueStep):
    """Clip values, e.g. to a common sensor range (``low=-78.5, high=78.5`` for ±8 g).

    Channels: unchanged, clipped in place; with ``into``, the clipped copies are added.
    """

    kind: Literal["clip"] = "clip"
    low: float | None = None
    high: float | None = None
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Clip the channels of ``modalities``."""
        return cleaning.clip(ds, self.low, self.high, modalities)


class Trim(Step):
    """Drop ``start`` / ``end`` seconds from every session (device handling at the edges).

    Channels: unchanged.
    """

    kind: Literal["trim"] = "trim"
    start: float = Field(0.0, ge=0)
    end: float = Field(0.0, ge=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return cleaning.trim(ds, self.start, self.end)


class DropUnlabelled(Step):
    """Cut out unlabelled stretches longer than ``max_gap`` seconds, splitting sessions around them.

    Channels: unchanged.
    """

    kind: Literal["drop_unlabelled"] = "drop_unlabelled"
    max_gap: float = Field(0.0, ge=0)

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return cleaning.drop_unlabelled(ds, self.max_gap)


class Normalise(ValueStep):
    """Per-session or per-subject normalisation (``zscore``, ``robust`` or ``minmax``).

    Channels: unchanged, normalised in place (units are kept as the unit of origin); with ``into``, the normalised
    copies are added.
    """

    kind: Literal["normalise"] = "normalise"
    method: Literal["zscore", "robust", "minmax"] = "zscore"
    scope: Literal["session", "subject"] = "session"
    modalities: list[str] | None = None
    into: str | None = Field(None, description=INTO)

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:
        """Normalise the channels of ``modalities``."""
        return normalise_channels(ds, self.method, self.scope, modalities)


class VerticalHorizontal(Step):
    """Add gravity-aligned ``vertical`` / ``horizontal`` acceleration (orientation invariant about gravity).

    Channels: adds two axes per x/y/z sensor: ``wrist.acc.{x,y,z}`` -> + ``wrist.acc.vertical``,
    ``wrist.acc.horizontal``. With ``keep=False`` the x/y/z channels are dropped.
    """

    kind: Literal["vertical_horizontal"] = "vertical_horizontal"
    modalities: list[str] = ["acc"]
    cutoff: float = 0.3
    keep: bool = True

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return orientation.vertical_horizontal(ds, self.modalities, self.cutoff, self.keep)


class AddTilt(Step):
    """Add pitch / roll angles of each accelerometer.

    Channels: adds a ``tilt`` modality per sensor: ``wrist.acc.{x,y,z}`` -> + ``wrist.tilt.pitch``, ``wrist.tilt.roll``
    (radians).
    """

    kind: Literal["add_tilt"] = "add_tilt"
    modalities: list[str] = ["acc"]
    cutoff: float = 0.3

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return orientation.add_tilt(ds, self.modalities, self.cutoff)


class Rotate(Step):
    """Turn devices by a fixed rotation, every sensor of a device together.

    Every x/y/z (and dx/dy/dz) triad of ``acc``, ``gyro``, ``mag`` and the modalities derived from them (``acc_body``,
    ``acc_lp``, ...) at a placement is multiplied by the same rotation, so the sensors of a device stay consistent
    (see :func:`~har_datasets.transforms.orientation.rotate`). Use it to apply a rotation found once, for example
    by :func:`~har_datasets.transforms.orientation.align`, as part of a flow.

    Channels: names unchanged: ``wrist.acc.{x,y,z}`` -> ``wrist.acc.{x,y,z}``, turned.
    """

    kind: Literal["rotate"] = "rotate"
    rotation: list[list[float]] = Field(description="3 x 3 rotation matrix, row by row (determinant +1, no mirror)")
    placements: list[str] | None = Field(None, description="Placements to turn (default: every placement)")

    @field_validator("rotation")
    @classmethod
    def _proper(cls, value: list[list[float]]) -> list[list[float]]:
        orientation.as_rotation(value)
        return value

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return orientation.rotate(ds, self.rotation, placements=self.placements)


class RandomRotation(Step):
    """Turn each session's (or subject's) devices by a random rotation, as if worn differently every time.

    For testing how much a method depends on how devices are worn, and how well :class:`Align` undoes it. The
    rotation of a group depends only on ``seed``, the group and the placement, so the step is reproducible (and
    cacheable). Every sensor of a device turns together, as in :class:`Rotate`.

    Channels: names unchanged: ``wrist.acc.{x,y,z}`` -> ``wrist.acc.{x,y,z}``, turned.
    """

    kind: Literal["random_rotation"] = "random_rotation"
    by: Literal["session", "subject", "dataset"] = "session"
    rotations: Literal["any", "cube"] = Field(
        "any", description="'any' rotation, or 'cube': multiples of 90 degrees (axes swapped or inverted)"
    )
    seed: int = 0
    placements: list[str] | None = Field(None, description="Placements to turn (default: every placement)")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        random = orientation.Alignment.random(ds, self.by, self.rotations, seed=self.seed, placements=self.placements)
        return random.apply(ds)


class Align(Step):
    """Turn each session's (or subject's) devices into the frame most of them share.

    The rotation of each group is estimated from moments that turn with the device (direction of gravity, the
    covariances of the accelerometer and gyroscope) and applied to every sensor of the device: see
    :func:`~har_datasets.transforms.orientation.align`. To align one dataset to another, use that function.

    Channels: names unchanged: ``wrist.acc.{x,y,z}`` -> ``wrist.acc.{x,y,z}``, turned.
    """

    kind: Literal["align"] = "align"
    by: Literal["session", "subject"] = "session"
    rotations: Literal["any", "cube"] = Field(
        "any", description="'any' rotation, or 'cube': multiples of 90 degrees (axes swapped or inverted)"
    )
    placements: list[str] | None = Field(None, description="Placements to align (default: every placement)")
    modalities: list[str] = Field(["acc", "gyro"], description="Modalities to estimate orientation from")
    samples: Literal["labelled", "all"] = Field(
        "labelled", description="Estimate from labelled samples only (set-up periods mislead it), or from all"
    )

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        alignment = orientation.align(
            ds, by=self.by, rotations=self.rotations, placements=self.placements, modalities=self.modalities,
            samples=self.samples,
        )  # fmt: skip
        return alignment.apply(ds)


class Apply(Step):
    """Call any importable ``function(ds, **params) -> HARDataset``: the escape hatch for custom preprocessing.

    The cache key covers the import path, ``params`` and ``version``. The function's code is not hashed, so bump
    ``version`` whenever its behaviour changes.

    Channels: whatever the function returns; :meth:`Flow.trace <har_datasets.flows.Flow.trace>` shows them.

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
    """Split accelerometers into body and gravity components (see :func:`~har_datasets.transforms.separate_gravity`).

    Channels: each ``acc`` channel is replaced by two, named by ``body`` and ``gravity``: ``wrist.acc.x`` ->
    ``wrist.acc_body.x``, ``wrist.acc_grav.x``.
    """

    OMIT_DEFAULT = ("body", "gravity")
    kind: Literal["separate_gravity"] = "separate_gravity"
    cutoff: float = 0.3
    order: int = 3
    body: str = Field("acc_body", description="Modality of the body component (high-passed)")
    gravity: str = Field("acc_grav", description="Modality of the gravity component (low-passed)")

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return filters.separate_gravity(ds, self.cutoff, self.order, body=self.body, gravity=self.gravity)


class AddMagnitude(Step):
    """Append vector-norm channels for tri-axial sensors (``order`` 2 = Euclidean, 1, or ``"inf"``).

    Channels: adds one axis per x/y/z sensor of ``modalities``: ``wrist.acc.{x,y,z}`` -> + ``wrist.acc.norm``
    (``norm1`` for order 1, ``norminf`` for ``"inf"``).
    """

    kind: Literal["add_magnitude"] = "add_magnitude"
    modalities: list[str] = ["acc", "gyro"]
    order: float | Literal["inf"] = 2.0

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return derived.add_magnitude(ds, self.modalities, order=self.order)


class AddJerk(Step):
    """Append first-difference (jerk) channels for the given modalities.

    Channels: adds ``d<axis>`` for every channel of ``modalities``, in ``<unit>/s``: ``wrist.acc.x`` -> +
    ``wrist.acc.dx``. Order matters: after ``AddMagnitude``, ``wrist.acc.norm`` also gets ``wrist.acc.dnorm``.
    """

    kind: Literal["add_jerk"] = "add_jerk"
    modalities: list[str] = ["acc"]

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step."""
        return derived.add_jerk(ds, self.modalities)


class Union(Step):
    """Run several branches on the same input and concatenate their channels.

    Every branch starts from the same dataset; their outputs must share sampling rate and session lengths
    (so do any resampling before the union).

    Channels: every branch's, in order. Names must not collide across branches: to keep a raw and a processed
    version of the same channels, give the processed one another modality (``into``, or ``Rename``).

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
        raise ValueError(f"Duplicate channels {dupes}: give the new ones another modality (``into`` or ``Rename``)")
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
    | Task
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
    | Rotate
    | RandomRotation
    | Align
    | Union
    | Apply,
    Field(discriminator="kind"),
]


Union.model_rebuild()
