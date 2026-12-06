"""HHAR: Heterogeneity Human Activity Recognition (Stisen et al., 2015).

Nine users performed six scripted activities while carrying eight smartphones in a pouch at the waist and
wearing four smartwatches. Every device logged its accelerometer and gyroscope at the highest rate it
allows, so streams are irregular and differ by model; they are put on a common clock and resampled to a
uniform 50 Hz grid here.

The channel set of a :class:`DatasetInfo` is fixed, but phones (waist) and watches (wrist) sit at different
placements, so the data is exposed as two datasets built from the same download: ``hhar`` (phones) and
``hhar_watch`` (watches). Each session holds one device of one user.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pa_csv

from har_datasets.core.config import raw_dir as _raw_dir
from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.catalogue._signal import grid_valid_runs, interp_columns, intersect_runs, lowpass, nearest
from har_datasets.datasets.registry import register
from har_datasets.logging import logger

FS = 50.0
_MAX_GAP = 1.0  # s; larger gaps (in either clock) split a session
_MIN_LEN = 3.0  # s; shorter pieces are discarded
_STALL_WINDOW = 10.0  # s; look-ahead of the arrival-latency floor (longer than delivery stalls)
_SMOOTH_WINDOW = 2.0  # s; smoothing of the latency floor
_OVERSAMPLE = 200.0  # Hz; intermediate uniform grid before anti-alias filtering
_CUTOFF = 20.0  # Hz; anti-alias low-pass before decimating to FS
_DECIMATE = int(_OVERSAMPLE / FS)

_DIR = "Activity recognition exp"
#: device-id prefix -> (model name, kind)
_MODELS: dict[str, tuple[str, str]] = {
    "nexus4": ("LG Nexus 4", "phone"),
    "s3": ("Samsung Galaxy S3", "phone"),
    "s3mini": ("Samsung Galaxy S3 mini", "phone"),
    "samsungold": ("Samsung Galaxy S+", "phone"),
    "lgwatch": ("LG G Watch", "watch"),
    "gear": ("Samsung Galaxy Gear", "watch"),
}

_LABELS: dict[str, str | None] = {
    "bike": "cycling",
    "sit": "sitting",
    "stand": "standing",
    "walk": "walking",
    "stairsup": "stairs_up",
    "stairsdown": "stairs_down",
    "null": None,
}

_CITATION = (
    "@inproceedings{stisen2015smart, title={Smart Devices are Different: Assessing and Mitigating Mobile "
    "Sensing Heterogeneities for Activity Recognition}, author={Stisen, Allan and Blunck, Henrik and "
    "Bhattacharya, Sourav and Prentow, Thor Siiger and Kj{\\ae}rgaard, Mikkel Baun and Dey, Anind and "
    "Sonne, Tobias and Jensen, Mads M{\\o}ller}, booktitle={Proceedings of the 13th ACM Conference on "
    "Embedded Networked Sensor Systems (SenSys)}, pages={127--140}, year={2015}, publisher={ACM}, "
    "doi={10.1145/2809695.2809718}}"
)

_FILES = (
    RemoteFile(
        url="https://archive.ics.uci.edu/static/public/344/heterogeneity+activity+recognition.zip",
        filename="hhar.zip",
        sha256="8c9f8dd5f50074feaad2c5cec5d927a4fc8366324de26079629a3de3aef0e124",
    ),
)

_COMMON_NOTES = (
    "Source: the 'Activity recognition exp' CSVs; the 'Still exp' (devices lying still on a table) is not "
    "used. Units are already canonical (Android sensor API: acc m/s^2 including gravity, gyro rad/s); no "
    "conversion. "
    "Timing: rows are sorted by Creation_Time (the OS sensor timestamp, ns) within each user x device x sensor "
    "stream. Creation_Time is epoch-based for Nexus 4 but device uptime for the others, and on the Samsung "
    "devices it does not track wall time (S3/S3 mini creation clocks fall 100-360 s behind over a ~35 min "
    "recording; Gear creation clocks advance only while the watch is streaming). Arrival_Time (ms, a shared "
    "wall clock) is the clock the ground truth is aligned to (label boundaries coincide across devices in "
    "Arrival_Time only), but it is batched (up to ~85% duplicate values on the watches). So each sample's "
    "time is its Creation_Time plus a smooth estimate of the arrival latency (a forward-looking rolling minimum "
    f"of Arrival_Time - Creation_Time over {_STALL_WINDOW:g} s, then a {_SMOOTH_WINDOW:g} s rolling mean), computed "
    f"separately within pieces free of gaps > {_MAX_GAP:g} s in either clock or jumps > {_MAX_GAP:g} s in their "
    "offset. Samples that would go back in time are dropped, as are duplicate timestamps. "
    "Resampling: accelerometer and gyroscope are linearly interpolated onto a common "
    f"{_OVERSAMPLE:g} Hz grid where both have data, low-pass filtered (4th-order zero-phase Butterworth, "
    f"{_CUTOFF:g} Hz) and decimated to {FS:g} Hz. Grid points inside a gap > {_MAX_GAP:g} s in either stream "
    f"split the session; pieces shorter than {_MIN_LEN:g} s are dropped. "
    "Labels come from the accelerometer row nearest to each output sample. "
    "'null' (between and around activities) is unlabelled. No official train/test split (the paper uses "
    "leave-one-user-out and leave-one-model-out). Session meta: 'device' (e.g. 'nexus4_1'), 'model', 'kind' "
    "('phone' or 'watch'), 'part' (index of the gap-free piece within that user x device) and 'start' (Unix "
    "time in s of the first sample on the shared arrival clock, so devices of one user can be aligned). "
)

PHONE_INFO = DatasetInfo(
    name="hhar",
    title="Heterogeneity Activity Recognition (HHAR), smartphones",
    authors="Stisen et al.",
    year=2015,
    homepage="https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition",
    paper="https://doi.org/10.1145/2809695.2809718",
    citation=_CITATION,
    license="CC BY 4.0",
    fs=FS,
    n_subjects=9,
    channels=tuple(imu("waist", modalities=("acc", "gyro"))),
    labels=_LABELS,
    files=_FILES,
    description=(
        "9 users (a-i) performing biking, sitting, standing, walking, stairs up and stairs down in no fixed "
        "order (scripted, ~5 min each, on two set routes and two sets of stairs) while carrying 8 Android "
        "smartphones (2 each of LG Nexus 4, Samsung Galaxy S3, S3 mini and S+) in a pouch at the waist. "
        "Accelerometer and gyroscope at the highest rate each phone allows (~200 Hz Nexus 4; S3 acc ~100 Hz, "
        "gyro ~200 Hz; S3 mini ~100 Hz; S+ ~50 Hz). Resampled to 50 Hz; each session is one phone of one user."
    ),
    notes=(
        _COMMON_NOTES
        + "Placement 'waist' is from secondary sources describing the protocol (phones in a pouch around the "
        "waist); the UCI page does not state it. Device orientation within the pouch is unknown and differs "
        "between phones. The two Samsung Galaxy S+ phones ('samsungold') have no gyroscope and are excluded. "
        "s3mini_2 logged only ~96k samples in bursts (~1% of the others) and contributes few sessions. "
        "Accelerometers saturate at +-2 g per axis (19.6 m/s^2) on the S3/S3 mini and +-4 g on the Nexus 4. "
        "Static |acc| differs by device (median 9.4-10.2 m/s^2 while sitting/standing), i.e. uncalibrated "
        "offsets, left as published. A few nexus4_1 rows of user a carry creation timestamps ~36 h earlier "
        "than the rest; they form pieces shorter than 3 s and are dropped."
    ),
)

WATCH_INFO = DatasetInfo(
    name="hhar_watch",
    title="Heterogeneity Activity Recognition (HHAR), smartwatches",
    authors="Stisen et al.",
    year=2015,
    homepage=PHONE_INFO.homepage,
    paper=PHONE_INFO.paper,
    citation=_CITATION,
    license="CC BY 4.0",
    fs=FS,
    n_subjects=9,
    channels=tuple(imu("wrist", modalities=("acc", "gyro"))),
    labels=_LABELS,
    files=_FILES,
    description=(
        "The smartwatch part of HHAR: the same 9 users and 6 activities as ``hhar``, recorded by 4 Android "
        "smartwatches (2 LG G Watch at ~200 Hz, 2 Samsung Galaxy Gear at ~100 Hz) worn on the arms. "
        "Resampled to 50 Hz; each session is one watch of one user."
    ),
    notes=(
        _COMMON_NOTES
        + "Placement: the watches were worn on the arms (secondary sources; side and which watch was on which "
        "arm are not documented), recorded as 'wrist' without a side. The watches streamed intermittently: "
        "for gear_2 and lgwatch_2 most of each recording is gaps > 1 s, and lgwatch_1 of users h and i is "
        "sparse, so the watch data is far shorter than the phone data and split into many sessions. Users "
        "with (almost) no data: lgwatch_1 user g, lgwatch_2 users b and h, gear_1/gear_2 user i. "
        "Accelerometers saturate at about +-2 g per axis (19.6 m/s^2) and the Gear gyroscopes at 8.73 rad/s. "
        "Gear gyroscopes have a static bias of ~0.05-0.1 rad/s, left as published."
    ),
)


_CATEGORY = pa.dictionary(pa.int32(), pa.string())
#: the columns read from the sensor CSVs, with their types
_COLUMN_TYPES = {
    "Arrival_Time": pa.int64(),
    "Creation_Time": pa.int64(),
    "x": pa.float32(),
    "y": pa.float32(),
    "z": pa.float32(),
    "User": _CATEGORY,
    "Device": _CATEGORY,
    "gt": _CATEGORY,
}


@dataclass
class _Stream:
    """One user x device x sensor stream, sorted by sample order."""

    t: np.ndarray  # seconds on the shared arrival clock, strictly increasing
    xyz: np.ndarray  # (n, 3) float64
    gt: np.ndarray  # native labels (str)


def _model(device: str) -> str:
    return device.rpartition("_")[0]


def _timeline(ct_ns: np.ndarray, at_ms: np.ndarray) -> np.ndarray:
    """Sample times (s, arrival clock): creation time plus a smooth arrival-latency estimate.

    The latency floor is a forward-looking rolling minimum of Arrival_Time - Creation_Time, so samples held
    back by a delivery stall inherit the latency of the backlog that follows, while a persistent shift
    (the creation clock pausing) stays a sharp step. Steps > 1 s and creation gaps > 1 s split the stream
    into pieces; within each piece the floor is smoothed with a short rolling mean.
    """
    ct = (ct_ns - ct_ns[0]).astype(np.float64) / 1e9
    at = (at_ms - at_ms[0]).astype(np.float64) / 1e3
    n = len(ct)
    dct = np.diff(ct)
    period = float(np.median(dct[dct > 0])) if (dct > 0).any() else 0.01
    off = pd.Series(at - ct)
    floor = off[::-1].rolling(max(1, round(_STALL_WINDOW / period)), min_periods=1).min()[::-1].to_numpy()
    brk = (dct > _MAX_GAP) | (np.abs(np.diff(floor)) > _MAX_GAP)
    cuts = [0, *(np.flatnonzero(brk) + 1).tolist(), n]
    smooth = max(1, round(_SMOOTH_WINDOW / period))
    t = np.empty(n)
    for a, b in pairwise(cuts):
        lat = pd.Series(floor[a:b]).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
        t[a:b] = ct[a:b] + lat
    t += float(at_ms[0]) / 1e3
    return t


def _read(path: Path, devices: frozenset[str]) -> dict[tuple[str, str], _Stream]:
    """Read one sensor CSV into per (user, device) streams for the given device models."""
    logger.info("hhar: reading {}", path.name)
    # pyarrow directly: the strings come out as categories without pandas converting them (3x faster)
    options = pa_csv.ConvertOptions(
        include_columns=list(_COLUMN_TYPES),
        column_types=_COLUMN_TYPES,
        strings_can_be_null=False,  # the label 'null' must not become missing
        null_values=[],
    )
    df = pa_csv.read_csv(path, convert_options=options).to_pandas()
    # the label of every category code (code -1, a missing label, would read "nan" as str() makes it)
    names = np.array([*map(str, df["gt"].cat.categories), "nan"], dtype=object)
    out: dict[tuple[str, str], _Stream] = {}
    for (user, device), grp in df.groupby(["User", "Device"], observed=True, sort=True):
        if _model(str(device)) not in devices or len(grp) < 2:
            continue
        g = grp.sort_values("Creation_Time", kind="stable")
        t = _timeline(g["Creation_Time"].to_numpy(), g["Arrival_Time"].to_numpy())
        prior = np.concatenate(([-np.inf], np.maximum.accumulate(t)[:-1]))
        keep = t > prior  # drop samples that go back in time and duplicate timestamps
        out[(str(user), str(device))] = _Stream(
            t=t[keep],
            xyz=g[["x", "y", "z"]].to_numpy(np.float64)[keep],
            gt=names[g["gt"].cat.codes.to_numpy()[keep]],
        )
    del df
    return out


def _interp(grid: np.ndarray, s: _Stream) -> np.ndarray:
    """The stream ``s`` linearly interpolated at the times ``grid`` (increasing), from the samples around them only.

    np.interp copies the whole stream on every call, so slicing it to the samples that bracket ``grid`` first saves
    most of the time and gives the same values.
    """
    lo = max(int(np.searchsorted(s.t, grid[0], side="right")) - 1, 0)
    hi = min(int(np.searchsorted(s.t, grid[-1], side="left")) + 1, len(s.t))
    return interp_columns(grid, s.t[lo:hi], s.xyz[lo:hi])


def _sessions(subject: str, device: str, acc: _Stream, gyro: _Stream) -> Iterator[RawSession]:
    """Resample one user x device to FS and yield its gap-free pieces."""
    start = max(acc.t[0], gyro.t[0])
    stop = min(acc.t[-1], gyro.t[-1])
    if stop - start < _MIN_LEN:
        return
    # grid k / _OVERSAMPLE for k0 <= k <= k1, on absolute multiples so decimation keeps a fixed phase; it is not built
    # whole, since a few stray samples can stretch it over a day and a half (user a, nexus4_1)
    k0 = int(np.ceil(start * FS)) * _DECIMATE
    k1 = int(np.floor(stop * _OVERSAMPLE))
    ok = intersect_runs(*(grid_valid_runs(s.t, k0, k1, _OVERSAMPLE, _MAX_GAP) for s in (acc, gyro)))
    model = _model(device)
    name, kind = _MODELS[model]
    part = 0
    for lo, b in zip(*ok, strict=True):
        a = int(lo) + (-int(lo)) % _DECIMATE  # start on a 50 Hz grid point
        if (b - a) / _OVERSAMPLE < _MIN_LEN:
            continue
        g = np.arange(k0 + a, k0 + int(b)) / _OVERSAMPLE
        hi = np.column_stack([_interp(g, acc), _interp(g, gyro)])
        data = lowpass(hi, _CUTOFF, _OVERSAMPLE)[::_DECIMATE]
        g50 = g[::_DECIMATE]
        labels = acc.gt[nearest(acc.t, g50)]  # label of the nearest accelerometer sample
        yield RawSession(
            subject=subject,
            data=data,
            labels=labels,
            meta={"device": device, "model": name, "kind": kind, "part": str(part), "start": f"{g50[0]:.2f}"},
        )
        part += 1


class _HHARBuilder(DatasetBuilder):
    """Shared HHAR conversion; subclasses choose the device kind (phones or watches)."""

    _prefix: str
    _devices: frozenset[str]

    @property
    def raw_dir(self) -> Path:
        """Both HHAR datasets share one download (under ``hhar``)."""
        return _raw_dir("hhar", self.home)

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one session per gap-free piece of each user x device recording."""
        base = next(p for p in root.rglob(_DIR) if p.is_dir())
        acc = _read(base / f"{self._prefix}_accelerometer.csv", self._devices)
        gyro = _read(base / f"{self._prefix}_gyroscope.csv", self._devices)
        for key in sorted(acc.keys() & gyro.keys()):
            subject, device = key
            yield from _sessions(subject, device, acc.pop(key), gyro.pop(key))


@register
class HHAR(_HHARBuilder):
    """HHAR smartphones (waist): one session per gap-free piece of each user x phone, 50 Hz."""

    info = PHONE_INFO
    _prefix = "Phones"
    _devices = frozenset({"nexus4", "s3", "s3mini"})  # samsungold (Galaxy S+) has no gyroscope


@register
class HHARWatch(_HHARBuilder):
    """HHAR smartwatches (wrist): one session per gap-free piece of each user x watch, 50 Hz."""

    info = WATCH_INFO
    _prefix = "Watch"
    _devices = frozenset({"lgwatch", "gear"})
