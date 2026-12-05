from __future__ import annotations

import numpy as np

from har_datasets.features import (
    PeakFeatures,
)

FS = 50.0


def test_peaks_find_the_frequency(sines):
    F = PeakFeatures(fs=FS).fit_transform(sines)
    rate = F[:, 0]  # peak_rate of channel 0
    assert np.allclose(rate, 2.0, atol=0.5)
