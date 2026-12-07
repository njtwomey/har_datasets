"""What every step shares: the :class:`Step` base class, the registry of step kinds, and helpers for steps.

Flows, pools and :class:`~har_datasets.flows.steps.Union` branches hold steps as :data:`AnyStep`: any step
instance, or (from JSON) a mapping whose ``kind`` names a registered step. Every built-in step registers itself; a
step of your own works the same way once registered::

    from typing import Literal

    from har_datasets.flows import Flow, Step, register_step


    @register_step
    class Spikes(Step):
        '''Clip values beyond ``limit`` standard deviations. Channels: unchanged.'''

        kind: Literal["spikes"] = "spikes"
        limit: float = 6.0

        def __call__(self, ds: HARDataset) -> HARDataset: ...


    flow = Flow(steps=[Spikes(limit=4)])
    Flow.model_validate_json(flow.model_dump_json()) == flow  # True, in any process that registered Spikes

A flow read from JSON can only use kinds registered in that process: register the class (import its module) before
reading flows that use it.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    JsonValue,
    PlainValidator,
    SerializationInfo,
    SerializeAsAny,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    model_serializer,
)

from har_datasets.core.dataset import HARDataset, Session
from har_datasets.core.fingerprint import derive, fingerprinting, json_floats
from har_datasets.core.info import ChannelSpec
from har_datasets.core.selectors import check_names, is_modality, is_placement
from har_datasets.core.vocabulary import base_modality


class Step(BaseModel):
    """Base class: a frozen, serialisable ``HARDataset -> HARDataset`` transformation.

    A concrete step has a field ``kind: Literal["<kind>"] = "<kind>"`` (its name in JSON) and is registered with
    :func:`register_step`, so flows holding it can be read back from JSON.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")
    #: fields left out of the step's JSON (and so of its cache keys) while they hold their default
    OMIT_DEFAULT: ClassVar[tuple[str, ...]] = ()
    #: list fields whose order does not matter: sorted in the JSON cache keys are derived from, so equivalent steps
    #: share a key
    SET_LIKE: ClassVar[tuple[str, ...]] = ()
    if TYPE_CHECKING:  # each step declares its own: kind: Literal["<kind>"] = "<kind>" (see register_step)
        kind: str

    @model_serializer(mode="wrap")
    def _compact(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> dict[str, Any]:
        """Leave out ``OMIT_DEFAULT`` fields at their default, so adding an option never changes existing keys.

        In JSON, non-finite floats are written as strings (see :func:`json_floats`). For a cache key, set-like
        lists are sorted and :meth:`_key_extra` is added.
        """
        data: dict[str, Any] = handler(self)
        for name in self.OMIT_DEFAULT:
            if getattr(self, name) == type(self).model_fields[name].get_default(call_default_factory=True):
                data.pop(name, None)
        if info.mode_is_json():
            data = json_floats(data)
        return self._canonical(data) if fingerprinting(info) else data

    def _canonical(self, data: dict[str, Any]) -> dict[str, Any]:
        """The dumped step as its cache key sees it: set-like lists sorted, plus :meth:`_key_extra`."""
        for name in self.SET_LIKE:
            if isinstance(data.get(name), list):
                data[name] = sorted(data[name])
        return {**data, **self._key_extra()}

    def _key_extra(self) -> dict[str, Any]:
        """What the cache key needs besides the step's fields (nothing, except for :class:`Apply`)."""
        return {}

    def __call__(self, ds: HARDataset) -> HARDataset:  # pragma: no cover - abstract
        """Apply the step."""
        raise NotImplementedError

    def apply(self, ds: HARDataset) -> HARDataset:
        """Apply the step and derive the output's fingerprint from the input's (see :mod:`.fingerprint`)."""
        out = self(ds)
        return out.with_fingerprint(derive(ds.fingerprint, self) if ds.fingerprint else None)


# ---------------------------------------------------------------------------------------------- the registry

#: kind -> step class, for every registered step (see :func:`register_step`)
_STEPS: dict[str, type[Step]] = {}


def step_kind(cls: type[Step]) -> str:
    """The ``kind`` a step class is written as in JSON (the default of its ``kind`` field).

    Raises:
        TypeError: If the class has no ``kind`` field with a string default.
    """
    field = cls.model_fields.get("kind")
    if field is None or not isinstance(field.default, str):
        raise TypeError(f'{cls.__name__} needs a field naming its kind, e.g. kind: Literal["my_step"] = "my_step"')
    return field.default


def _qualified(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def register_step[S: Step](cls: type[S]) -> type[S]:
    """Class decorator: register a step under its ``kind``, so flows holding it can be read back from JSON.

    Every built-in step is registered. Registering a class again under the same module and name (re-running a
    notebook cell that defines it) replaces the earlier one.

    Raises:
        TypeError: If the class has no ``kind`` field (see :func:`step_kind`).
        ValueError: If another class is registered under the same kind.
    """
    kind = step_kind(cls)
    existing = _STEPS.get(kind)
    if existing is not None and _qualified(existing) != _qualified(cls):
        raise ValueError(f"Step kind {kind!r} is already registered by {_qualified(existing)}: choose another kind")
    _STEPS[kind] = cls
    return cls


def registered_steps() -> dict[str, type[Step]]:
    """Every registered step class, by kind (in the order they were registered)."""
    return dict(_STEPS)


def _kinds() -> str:
    return ", ".join(sorted(_STEPS))


def validate_step(value: object, info: ValidationInfo | None = None) -> Step:
    """A registered step from a step instance, or from a mapping (e.g. parsed JSON) whose ``kind`` names one.

    Raises:
        ValueError: If the kind is not registered (the message lists those that are), or a step instance is of a
            class that is not registered under its kind (its JSON could not be read back).
    """
    if isinstance(value, Step):
        cls = type(value)
        registered = _STEPS.get(value.kind) if isinstance(getattr(value, "kind", None), str) else None
        if registered is None or _qualified(registered) != _qualified(cls):
            raise ValueError(
                f"{cls.__name__} is not a registered step (registered kinds: {_kinds()}): decorate it with "
                "@register_step, with a kind of its own, so flows holding it can be read back from JSON"
            )
        return value
    if isinstance(value, Mapping):
        kind = value.get("kind")
        cls_ = _STEPS.get(kind) if isinstance(kind, str) else None
        if cls_ is None:
            what = f"Unknown step kind {kind!r}" if kind is not None else "A step needs a 'kind'"
            raise ValueError(
                f"{what}; registered kinds: {_kinds()}. Register a step of your own with "
                "har_datasets.flows.register_step (import its module) before reading flows that use it"
            )
        return cls_.model_validate(value, context=info.context if info is not None else None)
    raise ValueError(f"A step must be a Step or a mapping with a 'kind', got {type(value).__name__}")


#: any registered step: the type of the steps of a :class:`~har_datasets.flows.Flow`, a
#: :class:`~har_datasets.flows.Pool` and the branches of a :class:`~har_datasets.flows.steps.Union`. Each step is
#: written with its own fields (and read back by its ``kind``, see :func:`validate_step`)
type AnyStep = Annotated[
    SerializeAsAny[Step], PlainValidator(validate_step, json_schema_input_type=dict[str, JsonValue])
]


# ---------------------------------------------------------------------------------------------- helpers


#: what ``into`` does, for the steps that take it
INTO = (
    'Write the output to new channels of this modality and keep the input, e.g. "acc_lp"; "{modality}" stands for '
    "each input channel's own modality"
)


def below_nyquist(step: Step, ds: HARDataset, **cutoffs: float | None) -> None:
    """Check filter cut-offs (in Hz) against the data's Nyquist frequency.

    Raises:
        ValueError: If a cut-off is at or above half the sampling rate.
    """
    nyquist = ds.fs / 2
    for name, value in cutoffs.items():
        if value is not None and value >= nyquist:
            raise ValueError(
                f"{type(step).__name__}: {name}={value:g} Hz is not below the Nyquist frequency of {ds.name} "
                f"({nyquist:g} Hz at fs={ds.fs:g} Hz); lower it, or resample to a higher rate first"
            )


def describe(step: Step, ds: HARDataset) -> str:
    """How messages name a step applied to a dataset: ``"Lowpass on pamap2"``."""
    return f"{type(step).__name__} on {ds.name}"


def check_modalities(step: Step, ds: HARDataset, modalities: list[str] | None) -> bool:
    """Check the modalities a step names (see :mod:`har_datasets.core.selectors`).

    Modalities the step was given that the dataset lacks are warned about. A step's default modalities (such as
    ``AddMagnitude``'s ``["acc", "gyro"]``) apply to those present, with a warning only if none is.

    Returns:
        Whether any channel of them is present (always True for None: every modality).

    Raises:
        ValueError: If a modality is not in the vocabulary.
    """
    if modalities is None:
        return True
    present = {c.modality for c in ds.channels}
    field = type(step).model_fields.get("modalities")
    default = field is not None and modalities == field.get_default(call_default_factory=True)
    where = describe(step, ds)
    absent = check_names("modalities", modalities, present, known=is_modality, where=where, warn=not default)
    found = len(absent) < len(set(modalities))
    if not found and default:
        warnings.warn(
            f"{where}: none of its default modalities {modalities} is in this dataset (it has {sorted(present)}); "
            "unchanged",
            UserWarning,
            stacklevel=3,
        )
    return found


def check_placements(step: Step, ds: HARDataset, placements: list[str] | None) -> None:
    """Check the placements a step names (see :mod:`har_datasets.core.selectors`)."""
    present = {c.placement for c in ds.channels}
    check_names("placements", placements, present, known=is_placement, where=describe(step, ds))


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
    SET_LIKE = ("modalities",)
    if TYPE_CHECKING:  # declared by each subclass, so the fields keep their place (and fingerprints) in its JSON
        modalities: list[str] | None
        into: str | None

    def values(self, ds: HARDataset, modalities: list[str] | None) -> HARDataset:  # pragma: no cover - abstract
        """The transformed dataset, changing only channels of ``modalities`` (all if None)."""
        raise NotImplementedError

    def check(self, ds: HARDataset) -> None:
        """Check the step's parameters against the data (e.g. cut-offs against the Nyquist frequency)."""

    def __call__(self, ds: HARDataset) -> HARDataset:
        """Apply the step in place, or to copies of the channels named by ``into``.

        Modalities the dataset lacks are ignored with a warning (unknown ones raise); with none of them present, the
        dataset is returned unchanged.
        """
        if not check_modalities(self, ds, self.modalities):
            return ds
        self.check(ds)
        if self.into is None:
            return self.values(ds, self.modalities)
        copy = copy_channels(ds, self.modalities, self.into)
        # name the copies' modalities: with None, binary channels named by ``modalities`` would be left unprocessed
        return concat_channels([ds, self.values(copy, sorted({c.modality for c in copy.channels}))])


def concat_channels(datasets: list[HARDataset]) -> HARDataset:
    """Concatenate the channels of datasets derived from the same sessions.

    Raises:
        ValueError: If sampling rates, sessions (count, length, subject, metadata), labels (classes and codes of every
            task) or channel names are incompatible.
    """
    first = datasets[0]
    for d in datasets[1:]:
        if d.fs != first.fs or len(d.sessions) != len(first.sessions):
            raise ValueError("Union branches must keep the same sampling rate and sessions")
        if any(len(a) != len(b) for a, b in zip(d.sessions, first.sessions, strict=True)):
            raise ValueError("Union branches produced sessions of different lengths")
        if (d.target, d.classes, dict(d.tasks)) != (first.target, first.classes, dict(first.tasks)):
            raise ValueError("Union branches produced different classes or tasks: relabel before the union")
        for a, b in zip(d.sessions, first.sessions, strict=True):
            if a.subject != b.subject or dict(a.meta) != dict(b.meta):
                raise ValueError("Union branches produced different sessions: filter and split before the union")
            if not _same_codes(a, b):
                raise ValueError(
                    "Union branches produced different labels for the same rows (a branch trims, shifts or relabels "
                    "the sessions): do that before the union"
                )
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


def _same_codes(a: Session, b: Session) -> bool:
    """Whether two sessions have the same labels for every task."""
    pairs = [(a.labels, b.labels), *((a.tasks[k], b.tasks[k]) for k in a.tasks)]
    return all(x is y or np.array_equal(x, y) for x, y in pairs)
