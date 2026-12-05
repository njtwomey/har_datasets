"""MEx: Multi-modal Exercises Dataset for Human Activity Recognition (Wijekoon et al., 2019)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import DatasetInfo, RemoteFile, imu
from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register
from har_datasets.logging import logger

FS = 100.0
#: (source folder, placement) in channel order; ACT is the thigh sensor and ACW the wrist sensor (paper, sec. 2.2)
_SENSORS = (("act", "thigh"), ("acw", "wrist"))
_MAX_GAP_S = 1.0

INFO = DatasetInfo(
    name="mex",
    title="MEx: Multi-modal Exercises Dataset for Human Activity Recognition",
    authors="Wijekoon et al.",
    year=2019,
    homepage="https://archive.ics.uci.edu/dataset/500/mex",
    paper="https://doi.org/10.48550/arXiv.1908.08992",
    citation=(
        "@article{wijekoon2019mex, title={MEx: Multi-modal Exercises Dataset for Human Activity Recognition}, "
        "author={Wijekoon, Anjana and Wiratunga, Nirmalie and Cooper, Kay}, journal={arXiv preprint "
        "arXiv:1908.08992}, year={2019}, doi={10.48550/arXiv.1908.08992}}"
    ),
    license="CC BY 4.0",
    fs=FS,
    n_subjects=30,
    channels=(*imu("thigh", modalities=("acc",)), *imu("wrist", modalities=("acc",))),
    labels={
        "1": "knee_rolling",
        "2": "bridging",
        "3": "pelvic_tilt",
        "4": "clamshell",
        "5": "repeated_extension_in_lying",
        "6": "prone_punches",
        "7": "superman",
    },
    files=(
        RemoteFile(
            url="https://archive.ics.uci.edu/static/public/500/mex.zip",
            filename="mex.zip",
            sha256="617ee597d574822e2922b86e5cc3123e92e56427684058e081259a6bbc2f85df",
        ),
    ),
    description=(
        "30 adults (60% female, 8 physiotherapists or physiotherapy students) each performing 7 floor-based "
        "physiotherapy exercises for musculoskeletal disorders (knee rolling, bridging, pelvic tilt, the clam, "
        "repeated extension in lying, prone punches, superman) for up to about 60 s each, after a demonstration "
        "and without coaching. The clam was performed on both sides. Recorded with two Axivity AX3 tri-axial "
        "accelerometers (+-8 g, 100 Hz) on the wrist and thigh, plus a pressure mat and an overhead depth camera "
        "(not included here)."
    ),
    notes=(
        "Only the two body-worn accelerometers are used: folder act = thigh, acw = wrist (the paper's ACT/ACW "
        "abbreviations); the pressure mat and depth camera are dropped. The side (left/right, dominant) of either "
        "sensor is not documented, so placements are 'thigh' and 'wrist'. Acceleration is stored in g (1/64 g "
        "resolution, clipped at +-8 g) and converted to m/s^2; the wrist sensor saturates at +-8 g in several "
        "prone-punch recordings. Static magnitudes are about 0.96 g (thigh) and 0.99 g (wrist), left as published. "
        "Each act/acw file pair (one exercise of one subject) is one session (meta 'exercise', 'part', 'start'); "
        "the two files cover the same time span (start/end within 10 us) but their evenly spaced, "
        "millisecond-quantised timestamps imply different rates (about 102.9 Hz thigh, 96.6 Hz wrist), so both "
        "streams are linearly interpolated onto a common uniform 100 Hz grid over their overlap. A session would "
        "be split at timestamp gaps over 1 s (meta 'part' suffix), but none occur, and there are no missing "
        "values. Exercise 4 (the clam) has two recordings per subject, one per side (files *_1 and *_2, meta "
        "'part'); which file is which side is not documented, so both map to 'clamshell'. Subject 22 did the clam "
        "on one side only (7 recordings), giving 239 sessions. Labels come from the protocol (whole files); there "
        "is no within-recording segmentation, so set-up and rest moments inside a recording carry the exercise "
        "label. Recordings are documented as at most 60 s, but subjects 5, 6 and 7 have several 80-118 s files. "
        "The UCI zip also contains an unrelated mp3 and jpg, which are ignored. The paper evaluates with 5-user "
        "fold cross-validation without a published fold assignment, so no predefined split is given."
    ),
)


def _read(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Timestamps (s, epoch) and acceleration (g) of one accelerometer file, sorted and de-duplicated."""
    df = pd.read_csv(path, header=None, names=["t", "x", "y", "z"], engine="c")
    # whole-second rows omit the fractional part, hence ISO8601 rather than a fixed format
    t = pd.to_datetime(df["t"], format="ISO8601").to_numpy(dtype="datetime64[ns]").astype(np.int64) / 1e9
    xyz = df[["x", "y", "z"]].to_numpy(np.float64)
    t, idx = np.unique(t, return_index=True)
    if len(idx) != len(df):
        logger.warning("mex: {} has {} duplicate or unsorted timestamps", path.name, len(df) - len(idx))
    return t, xyz[idx]


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start (inclusive) and end (exclusive) indices of the True runs in ``mask``."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _in_gap(grid: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Which grid times fall strictly inside a gap longer than 1 s between consecutive samples of ``t``."""
    bad = np.zeros(len(grid), dtype=bool)
    for i in np.flatnonzero(np.diff(t) > _MAX_GAP_S):
        bad |= (grid > t[i]) & (grid < t[i + 1])
    return bad


@register
class MEx(DatasetBuilder):
    """MEx builder: thigh and wrist accelerometer files of each exercise aligned on a common 100 Hz grid."""

    info = INFO

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield one :class:`RawSession` per subject and exercise recording (split at gaps over 1 s)."""
        files = sorted(root.rglob("act/*/*_act_*.csv"))
        if not files:
            raise FileNotFoundError(f"mex: no act/*/*_act_*.csv files under {root}")
        for f_act in files:
            subject = f_act.parent.name
            exercise, _, part = f_act.stem.split("_")
            f_acw = f_act.parents[2] / "acw" / subject / f"{exercise}_acw_{part}.csv"
            if not f_acw.exists():
                logger.warning("mex: {} has no matching wrist file, skipped", f_act)
                continue
            streams = [_read(f) for f in (f_act, f_acw)]
            start = max(t[0] for t, _ in streams)
            stop = min(t[-1] for t, _ in streams)
            grid = start + np.arange(int(np.floor((stop - start) * FS + 1e-6)) + 1) / FS
            bad = np.zeros(len(grid), dtype=bool)
            for t, _ in streams:
                bad |= _in_gap(grid, t)
            data = np.column_stack([np.interp(grid, t, xyz[:, k]) * GRAVITY for t, xyz in streams for k in range(3)])
            label = str(int(exercise))
            for k, (s, e) in enumerate(zip(*_runs(~bad), strict=True)):
                yield RawSession(
                    subject=subject,
                    data=data[s:e],
                    labels=np.full(e - s, label),
                    meta={
                        "exercise": label,
                        "part": part if k == 0 else f"{part}.{k}",
                        "start": str(pd.Timestamp(grid[s], unit="s")),
                    },
                )
