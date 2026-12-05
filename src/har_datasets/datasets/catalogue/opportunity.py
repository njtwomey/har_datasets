"""OPPORTUNITY Activity Recognition (Roggen et al., 2010; Chavarriaga et al., 2013).

The raw files carry several label tracks; this module registers one dataset per track used here, both
built from the same download and the same body-worn channels:

* ``opportunity``: modes of locomotion (stand, walk, sit, lie).
* ``opportunity_gestures``: the 17 mid-level gestures of the 2011 challenge (open/close doors, fridge,
  dishwasher and drawers, clean table, drink from cup, toggle switch).
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from har_datasets.core.config import raw_dir
from har_datasets.core.info import ChannelSpec, DatasetInfo, RemoteFile, imu
from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import register
from har_datasets.logging import logger

FS = 30.0
_MAX_GAP = int(FS)  # NaN runs up to 1 s are interpolated; longer ones split the session
_MIN_LEN = int(FS)  # fragments shorter than 1 s between long NaN runs are dropped

# 0-based column indices in the 250-column .dat files (column_names.txt is 1-based).
#: Xsens IMUs on the motion jacket: (placement, column of accX); acc, gyro and mag xyz are contiguous.
_IMUS = (
    ("upper_back", 37),  # BACK
    ("upper_arm_right", 50),  # RUA
    ("forearm_right", 63),  # RLA
    ("upper_arm_left", 76),  # LUA
    ("forearm_left", 89),  # LLA
)
#: InertiaCube3 shoe sensors: (placement, column of Body_Ax, column of AngVelBodyFrameX)
_SHOES = (("ankle_left", 108, 111), ("ankle_right", 124, 127))
#: wireless 3D accelerometers kept: (placement, column of accX)
_ACCS = (
    ("hip", 4),  # HIP
    ("knee_right", 1),  # RKN^ (just above the right knee)
    ("wrist_left", 31),  # LWR
)
_LOCOMOTION_COL = 243
_GESTURE_COL = 249

_IMU_MG = 9.8 / 1000  # IMU and shoe acc are stored as round(m/s^2 / 9.8 * 1000)
_ACC_MG = GRAVITY / 1000  # wireless accelerometers are stored in milli-g
_MILLI = 1e-3  # gyro (rad/s) and mag (a.u.) are stored multiplied by 1000


def _layout() -> tuple[tuple[int, ...], tuple[float, ...], tuple[ChannelSpec, ...]]:
    """Source columns, scale factors to canonical units and channel specs, in channel order."""
    cols: list[int] = []
    scale: list[float] = []
    chans: list[ChannelSpec] = []
    for placement, c in _IMUS:
        chans += imu(placement, modalities=("acc", "gyro", "mag"), units={"mag": "a.u."})
        cols += range(c, c + 9)
        scale += [_IMU_MG] * 3 + [_MILLI] * 6
    for placement, acc, gyro in _SHOES:
        chans += imu(placement, modalities=("acc", "gyro"))
        cols += [*range(acc, acc + 3), *range(gyro, gyro + 3)]
        scale += [_IMU_MG] * 3 + [_MILLI] * 3
    for placement, c in _ACCS:
        chans += imu(placement, modalities=("acc",))
        cols += range(c, c + 3)
        scale += [_ACC_MG] * 3
    return tuple(cols), tuple(scale), tuple(chans)


_COLS, _SCALE, CHANNELS = _layout()

_FILES = (
    RemoteFile(
        url="https://archive.ics.uci.edu/static/public/226/opportunity+activity+recognition.zip",
        filename="opportunity.zip",
        sha256="3df913b5e5a987d309596350385087737784c9d4b811389536eb3a9bcaf6f1d0",
    ),
)

_CITATION = (
    "@inproceedings{roggen2010collecting, title={Collecting complex activity datasets in highly rich networked "
    "sensor environments}, author={Roggen, Daniel and Calatroni, Alberto and Rossi, Mirco and Holleczek, Thomas "
    'and F{\\"o}rster, Kilian and Tr{\\"o}ster, Gerhard and Lukowicz, Paul and Bannach, David and Pirkl, Gerald '
    "and Ferscha, Alois and Doppler, Jakob and Holzmann, Clemens and Kurz, Marc and Holl, Gerald and "
    "Chavarriaga, Ricardo and Sagha, Hesam and Bayati, Hamidreza and Creatura, Marco and Mill{\\'a}n, "
    "Jos{\\'e} del R.}, booktitle={Seventh International Conference on Networked Sensing Systems (INSS)}, "
    "pages={233--240}, year={2010}, organization={IEEE}, doi={10.1109/INSS.2010.5573462}}\n"
    "@article{chavarriaga2013opportunity, title={The Opportunity challenge: A benchmark database for on-body "
    "sensor-based activity recognition}, author={Chavarriaga, Ricardo and Sagha, Hesam and Calatroni, Alberto "
    "and Digumarti, Sundara Tejaswi and Tr{\\\"o}ster, Gerhard and Mill{\\'a}n, Jos{\\'e} del R. and Roggen, "
    "Daniel}, journal={Pattern Recognition Letters}, volume={34}, number={15}, pages={2033--2042}, year={2013}, "
    "doi={10.1016/j.patrec.2012.12.014}}"
)

_DESCRIPTION = (
    "4 subjects in a sensor-rich room simulating a studio flat (kitchen, deckchair, doors, table). Each did 5 "
    "loosely scripted activity-of-daily-living runs (ADL1-ADL5: get up, groom, walk outside, prepare and drink "
    "coffee, prepare and eat a sandwich, clean up, lie down) and 1 drill run of 20 repetitions of the gestures, "
    "about 8 h in total at 30 Hz. Labels were annotated from video on several tracks: modes of locomotion, "
    "left/right-arm low-level actions and objects, 17 mid-level gestures (derived from the low-level actions) "
    "and 5 high-level activities. Body-worn sensors: 5 Xsens IMUs on a motion jacket (back, both upper and "
    "lower arms), 2 InertiaCube3 IMUs on the shoes and 12 wireless 3D accelerometers; the release also has "
    "object, ambient and localisation sensors, which are not used here."
)

_NOTES = (
    "Channels: the 5 jacket IMUs (acc, gyro, mag), the 2 shoe IMUs (body-frame acceleration Body_A and "
    "body-frame angular velocity AngVelBodyFrame) and 3 of the 12 wireless accelerometers (HIP, RKN^, LWR). "
    "Dropped: quaternions, shoe Euler angles, nav-frame acceleration/angular velocity and compass, UWB "
    "localisation tags, object and ambient sensors. Of the wireless accelerometers, BACK, RUA^, RUA_, LUA^ "
    "and LUA_ sit at the same site as a jacket IMU and cannot be given distinct placement names; RH and LH are "
    "missing for whole runs (RH in all of S1 and S2-ADL1/ADL5/Drill, LH in S1-ADL2/ADL5 and S4-ADL3/ADL4), RWR "
    "is missing for 98% of S1-Drill (keeping it would discard that 30 min run), and RKN_ (just below the "
    "knee) has the worst packet loss (up to 25% NaN per run) next to the kept RKN^. "
    "Placements: shoe sensors are recorded as ankle_left/ankle_right (the vocabulary has no foot site); RKN^ "
    "as knee_right; HIP as hip (side not documented). "
    "Units (column_names.txt): jacket and shoe acceleration stored as round(m/s^2 / 9.8 * 1000) and "
    "converted back with 9.8; wireless accelerometers in milli-g converted with 9.80665 m/s^2 per g. Static "
    "acceleration norms check out at about 1.00 g for the jacket IMUs, 0.98-1.05 g for the wireless "
    "accelerometers (RUA^ reads ~1.09 g but is not used) and 0.98-1.03 g (left) / 0.89-0.93 g (right) for "
    "the shoes, whose right sensor reads low for every subject (left as published). Gyroscopes are stored as "
    "value*1000 with unit 'unknown'; dividing by 1000 gives rad/s, confirmed for the jacket IMUs by the "
    "magnetometer kinematics dm/dt = -w x m (correlation 0.5-0.9, scale ~0.93) and for the shoes by "
    "comparison with the derivative of their Euler angles. The shoe angular velocity is documented as 'mm/s', "
    "which is wrong. Magnetometers (value*1000, unit unknown) are divided by 1000 and kept as 'a.u.': Xsens "
    "normalises the field to the calibration site, giving norms around 0.75-0.9. "
    "Sessions: one .dat file per subject and run (meta 'run': ADL1-ADL5 or Drill; 'part' numbers the "
    "fragments). Timestamps are uniform (33/34 ms steps, no gaps). NaNs from packet loss: runs up to 1 s "
    "are linearly interpolated per channel; any longer run in any kept channel splits the session and "
    "fragments shorter than 1 s are dropped. Every file ends with a block in which all sensors are NaN "
    "(a few s to 3.7 min, longest in S2-ADL1 and S3-ADL1), and S4-Drill starts with one; these are trimmed. "
    "About 7.6 of the 8.05 h survive, split into ~265 fragments (many of a few seconds) by "
    "wireless-accelerometer dropouts, mostly RKN^ and HIP in S3 and S4; the jacket and shoe IMUs alone would "
    "keep 7.9 h in 24 sessions. Alignment between independently recorded sensor systems may jitter "
    "by ~100 ms according to the documentation. "
    "Standard split (not encoded, as it is by run rather than subject): in the 2011 challenge (Chavarriaga "
    "2013) labels were released for all runs of S1 and ADL1-ADL3 of S2-S4 (Drill runs are also commonly used "
    "for training), and ADL4-ADL5 of S2 and S3 were the test set for tasks A (locomotion) and B2 (gestures); "
    "the challenge added rotational noise to S4 ADL4-ADL5 for task C. The baseline in the same paper trains "
    "per subject on ADL1-ADL3 + Drill and tests on ADL4-ADL5. Filter sessions on meta 'run' to reproduce "
    "these."
)


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start (inclusive) and end (exclusive) indices of the True runs in ``mask``."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _fill(x: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs column by column (the segment edges are already valid)."""
    x = x.copy()
    idx = np.arange(len(x))
    for j in range(x.shape[1]):
        bad = np.isnan(x[:, j])
        if bad.any():
            x[bad, j] = np.interp(idx[bad], idx[~bad], x[~bad, j])
    return x


def _segments(t: np.ndarray, data: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) ranges free of time gaps over 1 s and of NaN runs over 1 s in any channel."""
    n = len(data)
    nan = np.isnan(data)
    keep = np.ones(n, dtype=bool)
    for col in nan.T:
        for s, e in zip(*_runs(col), strict=True):
            if e - s > _MAX_GAP:
                keep[s:e] = False
    breaks = np.zeros(n, dtype=bool)
    dt = np.diff(t)
    breaks[1:] = (dt > 1000.0) | (dt <= 0)
    segs = []
    for s, e in zip(*_runs(keep), strict=True):
        cuts = [s, *(np.flatnonzero(breaks[s + 1 : e]) + s + 1).tolist(), e]
        for a, b in pairwise(cuts):
            ok = np.flatnonzero(~nan[a:b].any(axis=1))  # trim edges with any missing channel
            if len(ok) and ok[-1] - ok[0] + 1 >= _MIN_LEN:
                segs.append((a + int(ok[0]), a + int(ok[-1]) + 1))
    return segs


def _info(name: str, title: str, labels: dict[str, str | None], notes: str) -> DatasetInfo:
    return DatasetInfo(
        name=name,
        title=title,
        authors="Roggen et al.; Chavarriaga et al.",
        year=2010,
        homepage="https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition",
        paper="https://doi.org/10.1109/INSS.2010.5573462",
        citation=_CITATION,
        license="CC BY 4.0",
        fs=FS,
        n_subjects=4,
        channels=CHANNELS,
        labels=labels,
        files=_FILES,
        description=_DESCRIPTION,
        notes=notes + " " + _NOTES,
    )


INFO = _info(
    "opportunity",
    "OPPORTUNITY Activity Recognition (modes of locomotion)",
    {"0": None, "1": "standing", "2": "walking", "4": "sitting", "5": "lying"},
    "Label track: Locomotion (column 244); 0 (no locomotion label) is unlabelled. Lie occurs only in the ADL "
    "runs (lying on the deckchair).",
)

INFO_GESTURES = _info(
    "opportunity_gestures",
    "OPPORTUNITY Activity Recognition (mid-level gestures)",
    {
        "0": None,
        "406516": "open_door_1",
        "406517": "open_door_2",
        "404516": "close_door_1",
        "404517": "close_door_2",
        "406520": "open_fridge",
        "404520": "close_fridge",
        "406505": "open_dishwasher",
        "404505": "close_dishwasher",
        "406519": "open_drawer_top",
        "404519": "close_drawer_top",
        "406511": "open_drawer_middle",
        "404511": "close_drawer_middle",
        "406508": "open_drawer_lower",
        "404508": "close_drawer_lower",
        "408512": "clean_table",
        "407521": "drinking",
        "405506": "toggle_switch",
    },
    "Label track: ML_Both_Arms (column 250), derived automatically from the low-level left/right-arm "
    "actions; 0 (null class, about 3/4 of the time) is unlabelled. Drawers 1/2/3 are the top/middle/lower "
    "drawers; 'Drink from Cup' maps to drinking. The challenge scores this 17-class task with the null class "
    "included as an 18th class; here null samples are unlabelled, so windowing drops them unless the caller "
    "keeps unlabelled windows.",
)


class _OpportunityBuilder(DatasetBuilder):
    """Shared OPPORTUNITY conversion; subclasses pick the label track."""

    #: 0-based column of the label track
    label_col: ClassVar[int]

    @property
    def raw_dir(self) -> Path:
        """Both label tracks share one download, stored under ``raw/opportunity``."""
        return raw_dir("opportunity", self.home)

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield the gap-free fragments of every subject/run file under ``root``."""
        files = sorted(root.rglob("S[0-9]-*.dat"))
        if not files:
            raise FileNotFoundError(f"{self.name}: no S<n>-<run>.dat files under {root}")
        scale = np.asarray(_SCALE)
        for f in files:
            subject, run = f.stem.split("-")
            df = pd.read_csv(f, sep=" ", header=None, engine="c", usecols=[0, self.label_col, *_COLS])
            t = df[0].to_numpy(np.float64)
            raw_labels = df[self.label_col].to_numpy(np.float64)
            data = df[list(_COLS)].to_numpy(np.float64) * scale
            del df
            if np.isnan(raw_labels).any():
                raise ValueError(f"{self.name}: {f.name} has missing labels")
            labels = raw_labels.astype(np.int64)
            segs = _segments(t, data)
            kept = sum(e - s for s, e in segs)
            logger.debug("{}: {} -> {} parts, {:.1%} of samples kept", self.name, f.name, len(segs), kept / len(t))
            for part, (s, e) in enumerate(segs):
                yield RawSession(
                    subject=subject,
                    data=_fill(data[s:e]),
                    labels=labels[s:e],
                    meta={"run": run, "part": str(part)},
                )


@register
class Opportunity(_OpportunityBuilder):
    """OPPORTUNITY with the modes-of-locomotion track (stand, walk, sit, lie)."""

    info = INFO
    label_col = _LOCOMOTION_COL


@register
class OpportunityGestures(_OpportunityBuilder):
    """OPPORTUNITY with the 17 mid-level gestures track."""

    info = INFO_GESTURES
    label_col = _GESTURE_COL
