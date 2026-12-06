"""Declarative preprocessing: compose transforms into serialisable, cacheable flows.

* :mod:`~har_datasets.flows.steps`: the steps (``Select``, ``Resample``, ``SeparateGravity``, ``Union``, ...), one
  module per family, and the registry that lets steps of your own work in flows read from JSON (``register_step``)
* :mod:`~har_datasets.flows.flow`: ``Flow`` (steps, then a ``Window`` or a multi-scale ``Ticker``), with prefix caching
* :mod:`~har_datasets.flows.presets`: named standard flows (``get_flow("standard")``)
* :mod:`~har_datasets.flows.pool`: ``Pool``: many datasets in one common space, windowed alike

The functions they wrap live in :mod:`har_datasets.transforms`.
"""

from har_datasets.flows.flow import Flow, Ticker, Window
from har_datasets.flows.pool import SAME_RECORDINGS, Pool
from har_datasets.flows.presets import FLOWS, get_flow
from har_datasets.flows.steps import (
    AddJerk,
    AddMagnitude,
    AddTilt,
    Align,
    AnyStep,
    Apply,
    Bandpass,
    Clip,
    Detrend,
    DropUnlabelled,
    Exclude,
    Filter,
    Highpass,
    Interpolate,
    Lowpass,
    MedianFilter,
    Normalise,
    RandomRotation,
    Relabel,
    Rename,
    Resample,
    Rotate,
    Select,
    SeparateGravity,
    Step,
    Task,
    Trim,
    Union,
    VerticalHorizontal,
    concat_channels,
    register_step,
    registered_steps,
)
from har_datasets.transforms.windowing import Scale

__all__ = [
    "FLOWS",
    "SAME_RECORDINGS",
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
    "Flow",
    "Highpass",
    "Interpolate",
    "Lowpass",
    "MedianFilter",
    "Normalise",
    "Pool",
    "RandomRotation",
    "Relabel",
    "Rename",
    "Resample",
    "Rotate",
    "Scale",
    "Select",
    "SeparateGravity",
    "Step",
    "Task",
    "Ticker",
    "Trim",
    "Union",
    "VerticalHorizontal",
    "Window",
    "concat_channels",
    "get_flow",
    "register_step",
    "registered_steps",
]
