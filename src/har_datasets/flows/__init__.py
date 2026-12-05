"""Declarative preprocessing: compose transforms into serialisable, cacheable flows.

* :mod:`~har_datasets.flows.steps`: the steps (``Select``, ``Resample``, ``SeparateGravity``, ``Union``, ...)
* :mod:`~har_datasets.flows.flow`: ``Flow`` (steps, then ``Window``), with prefix caching
* :mod:`~har_datasets.flows.presets`: named standard flows (``get_flow("standard")``)

The functions they wrap live in :mod:`har_datasets.transforms`.
"""

from har_datasets.flows.flow import Flow, Window
from har_datasets.flows.presets import FLOWS, get_flow
from har_datasets.flows.steps import (
    AddJerk,
    AddMagnitude,
    AddTilt,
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
    Relabel,
    Rename,
    Resample,
    Select,
    SeparateGravity,
    Step,
    Trim,
    Union,
    VerticalHorizontal,
    concat_channels,
)

__all__ = [
    "FLOWS",
    "AddJerk",
    "AddMagnitude",
    "AddTilt",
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
    "Relabel",
    "Rename",
    "Resample",
    "Select",
    "SeparateGravity",
    "Step",
    "Trim",
    "Union",
    "VerticalHorizontal",
    "Window",
    "concat_channels",
    "get_flow",
]
