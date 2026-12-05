"""Daphnet Freezing of Gait: Parkinson's patients wearing three accelerometers (Bachlin et al., 2010)."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register
from har_datasets.logging import logger

FS = 64.0
#: placements of the three sensors, in file column order (each: forward, vertical, lateral in mg)
_PLACEMENTS = ("ankle", "thigh", "lower_back")
#: one sample stays invalid for a sensor when all three axes are exactly 0 (sensor not streaming) or any axis
#: exceeds this magnitude (corrupted wireless packet); genuine values never exceed about 5.5 g
_GLITCH_MG = 6000.0
_MAX_FILL = int(FS)  # invalid runs up to 1 s are interpolated; longer ones are cut out of the session
_MAX_DT_MS = 1000.0  # timestamp jumps longer than this split a session

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

INFO = DatasetInfo(
    name="daphnet_fog",
    title="Daphnet Freezing of Gait Dataset in users with Parkinson's disease",
    authors="Bachlin et al.",
    year=2010,
    homepage="https://archive.ics.uci.edu/dataset/245/daphnet+freezing+of+gait",
    paper="https://doi.org/10.1109/TITB.2009.2036165",
    citation=(
        "@article{bachlin2010wearable, title={Wearable Assistant for Parkinson's Disease Patients With the Freezing "
        'of Gait Symptom}, author={B{\\"a}chlin, Marc and Plotnik, Meir and Roggen, Daniel and Maidan, Inbal and '
        'Hausdorff, Jeffrey M. and Giladi, Nir and Tr{\\"o}ster, Gerhard}, journal={IEEE Transactions on '
        "Information Technology in Biomedicine}, volume={14}, number={2}, pages={436--446}, year={2010}, "
        "doi={10.1109/TITB.2009.2036165}}"
    ),
    license="CC BY 4.0",
    fs=FS,
    n_subjects=10,
    channels=(*(c for p in _PLACEMENTS for c in imu(p, modalities=("acc",))),),
    labels={
        "0": None,
        "1": "walking",
        "2": "freezing_of_gait",
    },
    files=(
        RemoteFile(
            url="https://archive.ics.uci.edu/static/public/245/daphnet+freezing+of+gait.zip",
            filename="daphnet_fog.zip",
            sha256="27c6173b3acee75a69284903756b9011a00766c1bbb743c37fc884c5dbc39399",
        ),
    ),
    description=(
        "10 Parkinson's disease patients (7 male, 66.5 +/- 4.8 years) with a history of freezing of gait (FOG), "
        "recorded at the Tel Aviv Sourasky Medical Center in 2008 while performing walking tasks designed to "
        "provoke freezes: straight walking with 180 degree turns, random walking with stops and 360 degree turns, "
        "and an ADL-like task (entering rooms, fetching a drink). Three wireless 3D accelerometers at 64 Hz on the "
        "shank just above the ankle, the thigh just above the knee and the belt at the lower back. FOG episodes "
        "were annotated afterwards from video by physiotherapists; 8 h 20 min recorded, 237 FOG events, subjects "
        "4 and 10 never froze."
    ),
    notes=(
        "Acceleration converted from mg to m/s^2 (x 9.80665e-3); median norm over labelled samples is about 1.05 g "
        "(ankle), 0.99 g (thigh) and 1.02 g (lower back). Axes follow the documented channel order: x = horizontal "
        "forward, y = vertical (about +1 g when upright), z = horizontal lateral. Placements: 'ankle (shank)' -> "
        "ankle, 'thigh just above the knee' -> thigh, 'hip'/'trunk' (the paper: belt at the lower back) -> "
        "lower_back; body side is not documented. Labels: 0 (sensor set-up, debriefing and other activity outside "
        "the protocol) is unlabelled; 1 'experiment, no freeze' covers standing, walking, turning and the ADL task "
        "and is mapped to walking, so it contains stops and standing; 2 -> freezing_of_gait. Annotation onsets "
        "may jitter by up to a few hundred ms (readme). Sessions: one per run file (S<ss>R<rr>, meta 'run'); the "
        "readme says runs of a subject were split only for technical reasons. Timestamps are on a uniform 64 Hz "
        "grid with no gaps. Data quality: (1) a sensor reading exactly (0, 0, 0) means the sensor was not "
        "streaming; (2) isolated corrupted packets give values of 6-32 g (often the same values, e.g. 13144 or "
        "22596 mg) in about 0.03% of rows, mostly on the ankle, while genuine values stay below about 5.5 g; "
        "both are treated as missing. Missing runs up to 1 s are linearly interpolated per sensor (the longest "
        "corrupted run is 20 samples, the longest short dropout 63); longer runs are cut out and split the "
        "session (meta 'part'). Long dropouts: the thigh and lower-back sensors start streaming up to 7 s after "
        "the ankle in most runs (unlabelled set-up, trimmed); the thigh sensor is missing for the last 32,469 "
        "samples of S03R03 (all 21,121 labelled samples of that run, so the run is dropped) and the thigh and "
        "lower-back sensors for the last ~32,000 samples (8.3 min) of S10R01 (24,299 labelled samples lost). Segments "
        "without any labelled sample are dropped. In all about 12 min of 'no freeze' data is lost and no FOG data. "
        "The protocol's with/without auditory-feedback sessions are not identified in the files. No official split."
    ),
)


def _runs(mask: BoolArray) -> tuple[IntArray, IntArray]:
    """Start (inclusive) and end (exclusive) indices of the True runs in ``mask``."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _invalid(acc: FloatArray) -> BoolArray:
    """Rows where one tri-axial sensor (``acc``: n x 3, mg) is not streaming or sent a corrupted packet."""
    return np.asarray((acc == 0).all(axis=1) | (np.abs(acc) > _GLITCH_MG).any(axis=1))


def _fill(x: FloatArray, bad: BoolArray) -> FloatArray:
    """Linearly interpolate the rows of ``x`` flagged in ``bad`` (edges held at the nearest valid row)."""
    if not bad.any():
        return x
    idx = np.arange(len(x))
    out = x.copy()
    for j in range(x.shape[1]):
        out[bad, j] = np.interp(idx[bad], idx[~bad], x[~bad, j])
    return out


def _sessions(path: Path) -> Iterator[RawSession]:
    """Yield the labelled, gap-free sessions of one run file."""
    raw = pd.read_csv(path, sep=" ", header=None, engine="c", dtype=np.float64).to_numpy()
    t, acc, labels = raw[:, 0], raw[:, 1:10], raw[:, 10].astype(np.int64)
    del raw
    subject, run = path.stem[:3], path.stem[4:].lstrip("0")
    n = len(t)
    bad = [_invalid(acc[:, 3 * i : 3 * i + 3]) for i in range(len(_PLACEMENTS))]
    keep = np.ones(n, dtype=bool)
    for b in bad:
        for s, e in zip(*_runs(b), strict=True):
            if e - s > _MAX_FILL:
                keep[s:e] = False
    jumps = np.flatnonzero(np.diff(t) > _MAX_DT_MS) + 1
    for j in jumps:
        logger.warning("daphnet_fog: {} has a {:.0f} ms gap at sample {}", path.name, t[j] - t[j - 1], j)
    part = 0
    for s0, e0 in zip(*_runs(keep), strict=True):
        cuts = [int(s0), *(int(j) for j in jumps if s0 < j < e0), int(e0)]
        for s, e in pairwise(cuts):
            seg_labels = labels[s:e]
            if not (seg_labels > 0).any():
                continue
            cols = [_fill(acc[s:e, 3 * i : 3 * i + 3], b[s:e]) for i, b in enumerate(bad)]
            yield RawSession(
                subject=subject,
                data=np.concatenate(cols, axis=1) * (GRAVITY / 1000.0),
                labels=seg_labels,
                meta={"run": run, "part": str(part)},
            )
            part += 1
    lost = int(((labels > 0) & ~keep).sum())
    if lost:
        logger.info("daphnet_fog: {} loses {} labelled samples to sensor dropouts", path.name, lost)


@register
class DaphnetFoG(DatasetBuilder):
    """Builder for Daphnet Freezing of Gait; see ``INFO`` for provenance and notes."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield the sessions of every run file (``dataset/S<ss>R<rr>.txt``) under ``root``."""
        files = sorted(root.rglob("S[0-9][0-9]R[0-9][0-9].txt"))
        if not files:
            raise FileNotFoundError(f"daphnet_fog: no S<ss>R<rr>.txt files under {root}")
        for f in files:
            yield from _sessions(f)
