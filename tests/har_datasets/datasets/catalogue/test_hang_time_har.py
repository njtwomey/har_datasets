"""The Hang-Time HAR builder on a tiny CSV in the published format (no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from har_datasets.core.vocabulary import GRAVITY
from har_datasets.datasets.catalogue import hang_time_har as htm

#: (rows, coarse, basketball, locomotion) blocks at 50 Hz; a 2 s timestamp gap comes before the game
BLOCKS = [
    (150, "warmup", "not_labeled", "running"),
    (100, "not_labeled", "not_labeled", "standing"),  # 2 s between two phases: a break
    (50, "shooting_drill", "shot", "standing"),  # basketball labels win over locomotion
    (100, "shooting_drill", "not_labeled", "standing"),
    (150, "game", "dribbling", "running"),
]


@pytest.fixture
def raw(tmp_path):
    n = sum(b[0] for b in BLOCKS)
    t = np.arange(n) / 50.0
    t[400:] += 2.0  # the gap
    layers = {
        layer: np.concatenate([[block[k]] * block[0] for block in BLOCKS])
        for k, layer in enumerate(("coarse", "basketball", "locomotion"), start=1)
    }
    stamps = pd.Timestamp("2022-11-03 10:00:00") + pd.to_timedelta(np.round(t * 1000).astype(np.int64), unit="ms")
    df = pd.DataFrame({
        "timestamp": stamps.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3],
        "acc_x": 0.1, "acc_y": -1.0, "acc_z": np.round(np.sin(t), 4), **layers,
    })  # fmt: skip
    folder = tmp_path / "extracted" / "hangtime_har"
    folder.mkdir(parents=True)
    df.to_csv(folder / "ac59_na.csv", index=False)
    return tmp_path / "extracted"


def test_phases_labels_and_units(raw, home):
    ds = htm.HangTimeHAR(home=home).build(root=raw, strict=False)
    assert [(s.meta["phase"], len(s)) for s in ds.sessions] == [
        ("warmup", 150), ("break", 100), ("drills", 150), ("game", 150),
    ]  # fmt: skip
    names = [list(np.array([*ds.classes, ""])[s.labels]) for s in ds.sessions]
    assert set(names[0]) == {"running"} and set(names[3]) == {"dribbling"}
    assert names[2] == ["basketball_shot"] * 50 + ["standing"] * 100
    s = ds.sessions[3]
    assert s.meta["country"] == "usa" and s.meta["watch_wrist"] == "dominant"
    np.testing.assert_allclose(s.data[:, :2], np.tile([0.1 * GRAVITY, -GRAVITY], (150, 1)), rtol=1e-6)
    t = (np.arange(400, 550) / 50.0) + 2.0
    np.testing.assert_allclose(s.data[:, 2], np.round(np.sin(t), 4) * GRAVITY, rtol=1e-5, atol=1e-6)
