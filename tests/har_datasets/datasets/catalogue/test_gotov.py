"""The GOTOV builder on tiny raw files in the published format (no network)."""

from __future__ import annotations

import numpy as np
import pytest

from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.catalogue import gotov

T0 = 1_458_729_361_000  # ms
SECONDS = 10.0
#: the label of the wrist file by time: unlabelled, then standing, then walking
SEGMENTS = ((0.0, "NA"), (2.0, "standing"), (6.0, "walkingNormal"))


def label(t):
    names = [name for start, name in SEGMENTS if t >= start]
    return names[-1]


def geneactiv(path, x, y, z, labels=True):
    """A GENEActiv file at 600/7 Hz (times rounded to the ms); x, y, z are functions of time (s), in g."""
    k = np.arange(int(SECONDS * gotov._GENEACTIV_FS))
    t = k * 7.0 / 600.0
    lines = ['"","time","x","y","z","labels"']
    for i, ti in enumerate(t):
        lab = f'"{label(ti)}"' if labels and label(ti) != "NA" else "NA"
        lines.append(f'"{i}",{T0 + round(ti * 1000)},{x(ti):.6f},{y(ti):.6f},{z(ti):.6f},{lab}')
    path.write_text("\n".join(lines) + "\n")


def equivital(path):
    """A 256 Hz Equivital file whose accelerometer columns (mg; y before x, as published) are filled at 25.6 Hz."""
    lines = ['"","time","ECG.Lead.1","y","x","z","label"']
    for i in range(int(SECONDS * 256)):
        ti = i / 256.0
        acc = "100,-1000,0" if i % 10 == 0 else "NA,NA,NA"
        lab = f'"{label(ti)}"' if label(ti) != "NA" else "NA"
        lines.append(f'"{i}",{T0 + round(ti * 1000)},0.2,{acc},{lab}')
    path.write_text("\n".join(lines) + "\n")


def zero(t):
    return 0.0


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "extracted"
    for subject, ankle in (("GOTOV05", "GENEActiv-ankle"), ("GOTOV32", "GENEACtiv-ankle"), ("GOTOV09", None)):
        d = root / "Activity_Measurements" / subject
        d.mkdir(parents=True)
        # the ankle carries a 30 Hz vibration, which the 10.24 Hz anti-alias filter removes
        geneactiv(d / f"{subject}-{ankle or 'GENEActiv-ankle'}.csv",
                  lambda t: 0.1 + 0.5 * np.sin(2 * np.pi * 30.0 * t), lambda t: 0.2, lambda t: 0.3)  # fmt: skip
        geneactiv(d / f"{subject}-GENEActiv-wrist.csv", lambda t: 1.0, lambda t: 0.5 * np.sin(2 * np.pi * t), zero)
        geneactiv(d / f"{subject}-GENEActiv-chest.csv", lambda t: 0.4, zero, zero, labels=False)
        if subject != "GOTOV09":  # GOTOV09 has no Equivital file
            equivital(d / f"{subject}-equivital.csv")
    (root / "GOTOV_DataSummary.csv").write_text(
        "ID,trial_date,gender,age,weight,height,bmi\n"
        "GOTOV05,02/12/2015 09:22,man,62.8,83.2,167,29.8\n"
        "GOTOV32,03/12/2015 14:06,vrouw,66.2,74.5,177,23.8\n"
    )
    return root


@pytest.fixture
def ds(raw, home):
    return gotov.GOTOV(home=home).build(root=raw, strict=False)


def channel(ds, i, name):
    return ds.sessions[i].data[:, ds.channel_names.index(name)]


def test_subjects_need_all_four_devices(ds):
    assert ds.subjects == ["GOTOV05", "GOTOV32"]  # GOTOV09 lacks the Equivital; GOTOV32's ankle file is mixed-case
    assert ds.fs == 25.6 and len(ds.sessions) == 2


def test_devices_are_resampled_to_one_grid_in_m_per_s2(ds):
    n = len(ds.sessions[0])
    assert n == int(9_987 * 25.6 / 1000.0) + 1  # the common range ends with the GENEActiv's last sample (9.987 s)
    t = np.arange(n) / ds.fs
    inner = slice(26, -26)  # 1 s away from the edges of the filters
    np.testing.assert_allclose(channel(ds, 0, "wrist_right.acc.x"), GRAVITY, rtol=1e-5)
    np.testing.assert_allclose(channel(ds, 0, "wrist_right.acc.y")[inner],
                               0.5 * GRAVITY * np.sin(2 * np.pi * t[inner]), atol=0.02 * GRAVITY)  # fmt: skip
    # the 30 Hz vibration is gone, so it cannot alias into the 0-12.8 Hz band
    np.testing.assert_allclose(channel(ds, 0, "ankle_right.acc.x")[inner], 0.1 * GRAVITY, atol=0.01 * GRAVITY)
    np.testing.assert_allclose(channel(ds, 0, "chest_right.acc.x"), 0.4 * GRAVITY, rtol=1e-5)
    # the Equivital is in mg, and its columns are read by name
    np.testing.assert_allclose(channel(ds, 0, "chest_left.acc.x"), -GRAVITY, rtol=1e-5)
    np.testing.assert_allclose(channel(ds, 0, "chest_left.acc.y"), 0.1 * GRAVITY, rtol=1e-5)


def test_labels_come_from_the_wrist_file(ds):
    s = ds.sessions[0]
    t = np.arange(len(s)) / ds.fs
    names = np.array([*ds.classes, ""])[s.labels]  # -1 (unlabelled) picks ""
    expected = np.array(["" if label(ti) == "NA" else gotov.INFO.labels[label(ti)] for ti in t])
    # the latest wrist sample at or before a grid time may still carry the label before a boundary
    near = np.min(np.abs(t[:, None] - np.array([2.0, 6.0])[None]), axis=1) < 0.02
    np.testing.assert_array_equal(names[~near], expected[~near])
    assert set(names) == {"", "standing", "walking"}


def test_subject_meta_comes_from_the_summary(ds):
    assert ds.sessions[0].meta == {"sex": "male", "age": "62.8", "height_cm": "167", "weight_kg": "83.2", "bmi": "29.8"}
    assert ds.sessions[1].meta["sex"] == "female"
