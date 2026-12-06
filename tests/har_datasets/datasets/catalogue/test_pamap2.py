"""The PAMAP2 builder on a tiny .dat file in the published format (no network).

Source column c holds 100 + c, so the column mapping shows in the values; heart rate arrives every 10th row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from har_datasets.datasets.catalogue import pamap2

N = 600  # 6 s at 100 Hz
IMU_COLS = [base + off for _, base in pamap2._IMUS for off in pamap2._IMU_OFFSETS]


def recording() -> np.ndarray:
    x = np.tile(100.0 + np.arange(54), (N, 1))
    x[:, 0] = np.round(np.arange(N) * 0.01, 2)
    x[:, 1] = np.where(np.arange(N) < 300, 4, 0)  # walking, then transient
    x[:, 2] = np.nan
    x[5::10, 2] = 70.0 + np.arange(5, N, 10) / 100.0  # heart rate, from row 5
    x[:3, 3:20] = np.nan  # the hand IMU starts late: trimmed
    x[100:120, IMU_COLS[0]] = np.nan  # 0.2 s: interpolated
    x[300:450, IMU_COLS[-1]] = np.nan  # 1.5 s: splits the recording
    return x


@pytest.fixture
def raw(tmp_path):
    folder = tmp_path / "extracted" / "PAMAP2_Dataset" / "Protocol"
    folder.mkdir(parents=True)
    x = recording()
    lines = [" ".join("NaN" if np.isnan(v) else repr(float(v)) for v in row) for row in x]
    (folder / "subject101.dat").write_text("\n".join(lines) + "\n")
    return tmp_path / "extracted", folder / "subject101.dat"


def test_columns_units_and_gaps(raw, home):
    root, path = raw
    ds = pamap2.PAMAP2(home=home).build(root=root, strict=False)
    assert [(s.subject, s.meta["part"], len(s)) for s in ds.sessions] == [("101", "0", 297), ("101", "1", 150)]
    first = ds.sessions[0]
    np.testing.assert_array_equal(first.data[:, :-1], np.tile(100.0 + np.array(IMU_COLS), (297, 1)))
    rows = np.arange(3, 300)
    beats = np.arange(5, 300, 10)  # the readings within the session; it holds the first and last at its edges
    np.testing.assert_allclose(first.data[:, -1], np.interp(rows, beats, 70.0 + beats / 100.0), rtol=1e-6)
    assert first.data[0, -1] == first.data[2, -1] == np.float32(70.05)
    assert first.data[-1, -1] == np.float32(72.95)
    assert set(np.asarray(ds.classes)[first.labels[first.labels >= 0]]) == {"walking"}


def test_pyarrow_reads_what_the_c_engine_reads(raw):
    _, path = raw
    usecols = [0, 1, pamap2._HR_COL, *IMU_COLS]
    fast = pd.read_csv(path, sep=" ", header=None, engine="pyarrow", usecols=usecols)
    fast.columns = usecols
    slow = pd.read_csv(path, sep=" ", header=None, engine="c", usecols=usecols)
    pd.testing.assert_frame_equal(fast[usecols], slow[usecols], check_dtype=True)
