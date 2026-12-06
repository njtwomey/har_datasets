"""The OPPORTUNITY builder on tiny .dat files in the published format (no network).

The source column of channel k holds the constant 1000 * (k + 1), in the source unit, so the column mapping and the
unit conversion show in the values. Each label track holds native codes of its own.
"""

from __future__ import annotations

import numpy as np
import pytest

import har_datasets as hd
from har_datasets.datasets.catalogue import opportunity as opp

N_COLS = 250
FS = 30.0
#: native codes written into each label track, in blocks of 30 rows (1 s each)
CODES = {
    "activity": (1, 2, 0),  # standing, walking, unlabelled
    "gestures": (406520, 0, 407521),  # open_fridge, null, drinking
    "high_level": (102, 102, 0),  # coffee_time
    "left_arm_action": (205, 213, 0),  # reach, move
    "left_arm_object": (320, 0, 321),  # fridge, cup
    "right_arm_action": (402, 406, 407),  # stir (right arm only), open, sip
    "right_arm_object": (521, 521, 523),  # cup, lazy_chair
}
COLUMN = {"activity": opp._LOCOMOTION_COL, **opp._TASK_COLS}


def recording(n_blocks: int = 3, rows: int = 30) -> np.ndarray:
    n = n_blocks * rows
    x = np.zeros((n, N_COLS))
    x[:, 0] = np.round(np.arange(n) * 1000.0 / FS)  # ms, 33/34 ms steps
    for k, c in enumerate(opp._COLS):
        x[:, c] = 1000.0 * (k + 1)
    for task, codes in CODES.items():
        x[:, COLUMN[task]] = np.resize(np.repeat(codes, rows), n)
    return x


def write(path, x):
    lines = [" ".join("NaN" if np.isnan(v) else f"{v:g}" for v in row) for row in x]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "extracted" / "OpportunityUCIDataset" / "dataset"
    root.mkdir(parents=True)
    write(root / "S1-ADL1.dat", recording())
    gappy = recording(n_blocks=4)
    gappy[10:15, opp._COLS[0]] = np.nan  # 5 rows: interpolated
    gappy[45:85, opp._COLS[-1]] = np.nan  # 40 rows (> 1 s): split here
    write(root / "S2-Drill.dat", gappy)
    return tmp_path / "extracted"


@pytest.fixture
def ds(raw, home):
    return opp.Opportunity(home=home).build(root=raw, strict=False)


def test_the_other_label_tracks_are_tasks(ds):
    assert ds.classes == ("lying", "sitting", "standing", "walking")
    assert list(ds.tasks) == list(opp._TASK_COLS)
    assert "open_fridge" in ds.tasks["gestures"] and "drinking" in ds.tasks["gestures"]
    assert ds.tasks["high_level"] == ("cleanup", "coffee_time", "early_morning", "relaxing", "sandwich_time")
    assert "stir" in ds.tasks["right_arm_action"] and "stir" not in ds.tasks["left_arm_action"]


def test_every_track_labels_every_sample(ds):
    first = ds.sessions[0]
    assert (first.subject, first.meta["run"], len(first)) == ("S1", "ADL1", 90)
    for task, codes in CODES.items():
        mapping = opp.INFO.labels if task == "activity" else opp.INFO.tasks[task]
        classes = ds.classes if task == "activity" else ds.tasks[task]
        values = first.labels if task == "activity" else first.tasks[task]
        expected = [classes.index(mapping[str(c)]) if mapping[str(c)] else -1 for c in np.repeat(codes, 30)]
        np.testing.assert_array_equal(values, expected, err_msg=task)


def test_a_task_becomes_the_target(ds):
    gestures = ds.task("gestures")
    assert gestures.classes == ds.tasks["gestures"] and "activity" in gestures.tasks
    first = gestures.sessions[0]
    names = np.array([*gestures.classes, ""])[first.labels]
    assert names[:30].tolist() == ["open_fridge"] * 30 and names[30:60].tolist() == [""] * 30
    windows = gestures.window(1.0, 1.0)
    assert set(windows.y) <= {"open_fridge", "drinking"} and len(windows) > 0


def test_units_and_gaps(ds):
    # the first jacket IMU: acc stored as round(m/s^2 / 9.8 * 1000), gyro and mag * 1000
    first = ds.sessions[0]
    np.testing.assert_allclose(first.data[0, :3], [9.8 * 1, 9.8 * 2, 9.8 * 3], rtol=1e-6)
    np.testing.assert_allclose(first.data[0, 3:6], [4.0, 5.0, 6.0], rtol=1e-6)
    drill = [s for s in ds.sessions if s.meta["run"] == "Drill"]
    assert [(s.meta["part"], len(s)) for s in drill] == [("0", 45), ("1", 35)]
    np.testing.assert_allclose(drill[0].data[:, 0], 9.8, rtol=1e-6)  # the 5 missing rows are filled


def test_opportunity_gestures_is_no_longer_a_dataset():
    assert "opportunity" in hd.list_datasets() and "opportunity_gestures" not in hd.list_datasets()
    with pytest.raises(KeyError, match="opportunity_gestures"):
        hd.get_info("opportunity_gestures")
