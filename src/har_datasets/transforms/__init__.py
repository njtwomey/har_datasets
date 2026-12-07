"""The preprocessing flow: continuous sessions -> cleaned/derived signals -> windows.

* :mod:`~har_datasets.transforms.resample`: sampling-rate conversion
* :mod:`~har_datasets.transforms.filters`: Butterworth filtering, gravity separation
* :mod:`~har_datasets.transforms.derived`: magnitude and jerk channels
* :mod:`~har_datasets.transforms.windowing`: fixed-length and multi-scale (ticker) segmentation
* :mod:`~har_datasets.transforms.taper`: window functions (Hann, Hamming, ...) applied to windows
* :mod:`~har_datasets.transforms.orientation`: orientation-free signals; rotating and aligning devices
* :mod:`~har_datasets.transforms.harmonise`: align several datasets for cross-dataset work
"""

from har_datasets.transforms.cleaning import clip, drop_unlabelled, interpolate_missing, min_duration, trim
from har_datasets.transforms.derived import add_jerk, add_magnitude
from har_datasets.transforms.filters import detrend, filter_signal, median_filter, separate_gravity
from har_datasets.transforms.harmonise import harmonise
from har_datasets.transforms.normalise import normalise
from har_datasets.transforms.orientation import Alignment, add_tilt, align, rotate, vertical_horizontal
from har_datasets.transforms.resample import resample
from har_datasets.transforms.taper import taper, taper_weights
from har_datasets.transforms.windowing import Scale, make_multiscale_windows, make_windows

__all__ = [
    "Alignment",
    "Scale",
    "add_jerk",
    "add_magnitude",
    "add_tilt",
    "align",
    "clip",
    "detrend",
    "drop_unlabelled",
    "filter_signal",
    "harmonise",
    "interpolate_missing",
    "make_multiscale_windows",
    "make_windows",
    "median_filter",
    "min_duration",
    "normalise",
    "resample",
    "rotate",
    "separate_gravity",
    "taper",
    "taper_weights",
    "trim",
    "vertical_horizontal",
]
