from __future__ import annotations

from har_datasets.features import (
    FilterBankFeatures,
)

FS = 50.0


def test_filterbank_energy_is_in_the_right_band(sines):
    fb = FilterBankFeatures(fs=FS, bands=[0.5, 1.5, 3.0, 10.0], statistics=["log_energy"]).fit(sines)
    F = fb.transform(sines).reshape(10, 6, -1)
    assert (F[:, :, 2] > F[:, :, [0, 1, 3]].max(axis=2)).all()  # 2 Hz lies in 1.5-3 Hz
