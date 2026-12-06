from __future__ import annotations

import numpy as np
import pytest

from har_datasets.flows import Bandpass, Highpass, Lowpass, SeparateGravity


def test_cutoffs_are_checked_against_the_nyquist_frequency(dataset):
    for step in (Lowpass(cutoff=30), Highpass(cutoff=25), Bandpass(low=1, high=40), SeparateGravity(cutoff=30)):
        with pytest.raises(ValueError, match=r"Nyquist frequency of synthetic \(25 Hz at fs=50 Hz\)"):
            step(dataset)
    Lowpass(cutoff=24)(dataset)


def test_bandpass_one_sided_is_a_low_or_high_pass(dataset):
    i = dataset.channel_names.index("chest.acc.x")
    low = Bandpass(high=3)(dataset).sessions[0].data[:, i]
    high = Bandpass(low=0.5)(dataset).sessions[0].data[:, i]
    np.testing.assert_allclose(low, Lowpass(cutoff=3)(dataset).sessions[0].data[:, i])
    np.testing.assert_allclose(high, Highpass(cutoff=0.5)(dataset).sessions[0].data[:, i])
