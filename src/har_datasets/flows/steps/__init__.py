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

Names a step selects by
-----------------------

Steps that name modalities, sites, placements, channels, subjects or classes check them when applied (see
:mod:`har_datasets.core.selectors`): a name that is not in the vocabulary (``modalities=["gyroo"]``) raises
``ValueError``; a known one that the dataset lacks is ignored with a ``UserWarning``, because standard flows are
applied to datasets that lack some sensors or classes. A step's default modalities (``AddMagnitude``'s ``acc`` and
``gyro``) apply to those present, warning only if none is. Parameters are checked when a step is made
(``Lowpass(order=0)`` or ``Bandpass(low=5, high=1)`` raise), and cut-offs against the data's Nyquist frequency when it
is applied.

Each step wraps a function from :mod:`har_datasets.transforms` with its parameters as data, which is what
makes flows configurable, comparable and cacheable. Add your own by subclassing :class:`Step` with a unique
``kind`` literal and registering it with :func:`register_step`: it then works in flows, pools and ``Union``
branches, and in their JSON (see :mod:`~har_datasets.flows.steps.base`).

Modules, one per family: :mod:`~.base` (``Step``, the registry, shared helpers), :mod:`~.selection`,
:mod:`~.sessions`, :mod:`~.cleaning`, :mod:`~.filtering`, :mod:`~.normalisation`, :mod:`~.derived`,
:mod:`~.orientation`, :mod:`~.branching` and :mod:`~.custom`.
"""

from har_datasets.flows.steps.base import (
    INTO,
    AnyStep,
    Step,
    ValueStep,
    below_nyquist,
    check_modalities,
    check_placements,
    concat_channels,
    copy_channels,
    describe,
    register_step,
    registered_steps,
    step_kind,
    validate_step,
)
from har_datasets.flows.steps.branching import Union
from har_datasets.flows.steps.cleaning import Clip, Interpolate, MedianFilter
from har_datasets.flows.steps.custom import Apply, source_hash
from har_datasets.flows.steps.derived import AddJerk, AddMagnitude, AddTilt, SeparateGravity, VerticalHorizontal
from har_datasets.flows.steps.filtering import Bandpass, Detrend, Highpass, Lowpass, Resample
from har_datasets.flows.steps.normalisation import Normalise
from har_datasets.flows.steps.orientation import Align, RandomRotation, Rotate
from har_datasets.flows.steps.selection import Exclude, Rename, Select
from har_datasets.flows.steps.sessions import DropUnlabelled, Filter, Relabel, Task, Trim

__all__ = [
    "INTO",
    "AddJerk",
    "AddMagnitude",
    "AddTilt",
    "Align",
    "AnyStep",
    "Apply",
    "Bandpass",
    "Clip",
    "Detrend",
    "DropUnlabelled",
    "Exclude",
    "Filter",
    "Highpass",
    "Interpolate",
    "Lowpass",
    "MedianFilter",
    "Normalise",
    "RandomRotation",
    "Relabel",
    "Rename",
    "Resample",
    "Rotate",
    "Select",
    "SeparateGravity",
    "Step",
    "Task",
    "Trim",
    "Union",
    "ValueStep",
    "VerticalHorizontal",
    "below_nyquist",
    "check_modalities",
    "check_placements",
    "concat_channels",
    "copy_channels",
    "describe",
    "register_step",
    "registered_steps",
    "source_hash",
    "step_kind",
    "validate_step",
]
