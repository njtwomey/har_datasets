"""OPPORTUNITY Activity Recognition (Roggen et al., 2010; Chavarriaga et al., 2013).

The raw files carry seven label tracks over the same recordings. The activity is the modes of locomotion (stand,
walk, sit, lie); the other six are tasks of the same dataset (see :meth:`HARDataset.task`):

* ``gestures``: the 17 mid-level gestures of the 2011 challenge (open/close doors, fridge, dishwasher and
  drawers, clean table, drink from cup, toggle switch), so ``hd.load("opportunity").task("gestures")``;
* ``high_level``: the 5 high-level activities (relaxing, coffee time, early morning, cleanup, sandwich time);
* ``left_arm_action``, ``left_arm_object``, ``right_arm_action``, ``right_arm_object``: the low-level action of
  each arm and the object it handles.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from har_datasets.core.info import ChannelSpec, DatasetInfo, RemoteFile, imu
from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.catalogue._signal import fill_gaps, segments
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
#: 0-based column of the activity track (Locomotion; column_names.txt numbers it 244)
_LOCOMOTION_COL = 243
#: 0-based columns of the other label tracks, by task name (column_names.txt: 245-250)
_TASK_COLS = {
    "gestures": 249,  # ML_Both_Arms
    "high_level": 244,  # HL_Activity
    "left_arm_action": 245,  # LL_Left_Arm
    "left_arm_object": 246,  # LL_Left_Arm_Object
    "right_arm_action": 247,  # LL_Right_Arm
    "right_arm_object": 248,  # LL_Right_Arm_Object
}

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


#: low-level actions (label_legend.txt; the left arm adds 200, the right arm 400). The legend's left-arm stir (202)
#: and spread (211) never occur, so they are left out.
_ACTIONS = {
    1: "unlock",
    2: "stir",
    3: "lock",
    4: "close",
    5: "reach",
    6: "open",
    7: "sip",
    8: "clean",
    9: "bite",
    10: "cut",
    11: "spread",
    12: "release",
    13: "move",
}
_UNUSED_LEFT_ACTIONS = frozenset({2, 11})
#: objects the arms handle (label_legend.txt; the left arm adds 300, the right arm 500)
_OBJECTS = {
    1: "bottle",
    2: "salami",
    3: "bread",
    4: "sugar",
    5: "dishwasher",
    6: "switch",
    7: "milk",
    8: "drawer_lower",
    9: "spoon",
    10: "knife_cheese",
    11: "drawer_middle",
    12: "table",
    13: "glass",
    14: "cheese",
    15: "chair",
    16: "door_1",
    17: "door_2",
    18: "plate",
    19: "drawer_top",
    20: "fridge",
    21: "cup",
    22: "knife_salami",
    23: "lazy_chair",
}

_TASKS: dict[str, dict[str, str | None]] = {
    "gestures": {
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
    "high_level": {
        "0": None,
        "101": "relaxing",
        "102": "coffee_time",
        "103": "early_morning",
        "104": "cleanup",
        "105": "sandwich_time",
    },
    "left_arm_action": {
        "0": None,
        **{str(200 + k): v for k, v in _ACTIONS.items() if k not in _UNUSED_LEFT_ACTIONS},
    },
    "left_arm_object": {"0": None, **{str(300 + k): v for k, v in _OBJECTS.items()}},
    "right_arm_action": {"0": None, **{str(400 + k): v for k, v in _ACTIONS.items()}},
    "right_arm_object": {"0": None, **{str(500 + k): v for k, v in _OBJECTS.items()}},
}

INFO = DatasetInfo(
    name="opportunity",
    title="OPPORTUNITY Activity Recognition",
    authors="Roggen et al.; Chavarriaga et al.",
    year=2010,
    homepage="https://archive.ics.uci.edu/dataset/226/opportunity+activity+recognition",
    paper="https://doi.org/10.1109/INSS.2010.5573462",
    citation=_CITATION,
    license="CC BY 4.0",
    fs=FS,
    n_subjects=4,
    channels=CHANNELS,
    labels={"0": None, "1": "standing", "2": "walking", "4": "sitting", "5": "lying"},
    tasks=_TASKS,
    files=_FILES,
    description=_DESCRIPTION,
    notes=(
        "Label tracks: the activity is Locomotion (column 244); 0 (no locomotion label) is unlabelled, and Lie "
        "occurs only in the ADL runs (lying on the deckchair). The other six tracks are tasks "
        "(``ds.task(name)`` makes one the target); in each, 0 is unlabelled. 'gestures' is ML_Both_Arms (column "
        "250), the 17 mid-level gestures, derived automatically from the low-level left/right-arm actions; the null "
        "class is about 3/4 of the time. Drawers 1/2/3 are the top/middle/lower drawers; 'Drink from Cup' maps to "
        "drinking. The challenge scores this 17-class task with the null class included as an 18th class; here null "
        "samples are unlabelled, so windowing drops them unless the caller keeps unlabelled windows. 'high_level' "
        "is HL_Activity (column 245: relaxing, coffee_time, early_morning, cleanup, sandwich_time). "
        "'left_arm_action' and 'left_arm_object' are LL_Left_Arm and LL_Left_Arm_Object (columns 246-247), "
        "'right_arm_action' and 'right_arm_object' are LL_Right_Arm and LL_Right_Arm_Object (columns 248-249): "
        "the low-level action of each arm (unlock, lock, close, reach, open, sip, clean, bite, cut, release, move, "
        "and for the right arm also stir and spread, which the left arm never does) and the object it handles "
        "(label_legend.txt; Drawer1/2/3 are drawer_top/middle/lower). " + _NOTES
    ),
)


@register
class Opportunity(DatasetBuilder):
    """OPPORTUNITY: modes of locomotion as the activity; gestures, high-level activities and arm tracks as tasks."""

    info = INFO
    #: 2: the other label tracks as tasks (opportunity_gestures was a second dataset for the gestures)
    version = "2"

    def generate_sessions(self, root: Path) -> Iterator[RawSession]:
        """Yield the gap-free fragments of every subject/run file under ``root``."""
        files = sorted(root.rglob("S[0-9]-*.dat"))
        if not files:
            raise FileNotFoundError(f"opportunity: no S<n>-<run>.dat files under {root}")
        scale = np.asarray(_SCALE)
        label_cols = [_LOCOMOTION_COL, *_TASK_COLS.values()]
        usecols = sorted({0, *label_cols, *_COLS})
        for f in files:
            subject, run = f.stem.split("-")
            df = pd.read_csv(f, sep=" ", header=None, engine="pyarrow", usecols=usecols)
            df.columns = usecols  # the pyarrow engine numbers the columns 0, 1, ... in the order of usecols
            t = df[0].to_numpy(np.float64)
            raw_labels = df[label_cols].to_numpy(np.float64)
            data = df[list(_COLS)].to_numpy(np.float64) * scale
            del df
            if np.isnan(raw_labels).any():
                raise ValueError(f"opportunity: {f.name} has missing labels")
            labels = raw_labels.astype(np.int64)
            breaks = np.zeros(len(t), dtype=bool)
            dt = np.diff(t)
            breaks[1:] = (dt > 1000.0) | (dt <= 0)  # ms
            # NaN runs over 1 s in any channel split a file; fragments are trimmed to rows where every channel is valid
            segs = segments(np.isnan(data), breaks, max_run=_MAX_GAP, min_len=_MIN_LEN)
            kept = sum(e - s for s, e in segs)
            logger.debug("opportunity: {} -> {} parts, {:.1%} of samples kept", f.name, len(segs), kept / len(t))
            for part, (s, e) in enumerate(segs):
                yield RawSession(
                    subject=subject,
                    data=fill_gaps(data[s:e]),
                    labels=labels[s:e, 0],
                    meta={"run": run, "part": str(part)},
                    tasks={name: labels[s:e, k] for k, name in enumerate(_TASK_COLS, start=1)},
                    t=t[s:e] / 1000.0,
                )
