from __future__ import annotations

import numpy as np
import pytest

from har_datasets import features as F
from har_datasets.features import (
    CepstralFeatures,
    ComplexityFeatures,
    EMDFeatures,
    FilterBankFeatures,
    NormFeatures,
    PeakFeatures,
    SensorNormFeatures,
    TemporalFeatures,
    WaveletFeatures,
)

FS = 50.0
NAMES = [f"wrist.acc.{a}" for a in "xyz"] + [f"wrist.gyro.{a}" for a in "xyz"]


@pytest.mark.parametrize(
    "extractor",
    [
        F.StatisticalFeatures(),
        F.SpectralFeatures(fs=50),
        F.SpectralFeatures(fs=50, bands=[0.5, 3, 10, 25]),
        F.AutoregressiveFeatures(order=3, reflection=True),
        F.AutoregressiveFeatures(method="yule_walker"),
        F.AutocorrelationFeatures(fs=50),
        F.CorrelationFeatures(),
        F.ECDFFeatures(n_components=5),
        F.Flatten(),
    ],
    ids=lambda e: type(e).__name__,
)
def test_shapes_names_and_finiteness(noise, extractor):
    out = extractor.fit(noise).transform(noise)
    assert out.shape[0] == len(noise)
    assert np.isfinite(out).all()
    assert out.shape[1] == len(extractor.get_feature_names_out())
    const = np.ones((3, 4, 128))
    assert np.isfinite(extractor.fit_transform(const)).all()


def test_channel_names_in_feature_names(noise):
    names = ["wrist.acc.x", "wrist.acc.y", "wrist.acc.z", "chest.acc.x"]
    f = F.StatisticalFeatures(statistics=["mean"], channel_names=names).fit(noise)
    assert list(f.get_feature_names_out()) == [f"{n}__mean" for n in names]
    c = F.CorrelationFeatures(scope="sensor", channel_names=names).fit(noise)
    assert len(c.get_feature_names_out()) == 3  # x-y, x-z, y-z on the wrist only
    with pytest.raises(ValueError):
        F.StatisticalFeatures(channel_names=["a"]).fit(noise)


@pytest.mark.parametrize(
    "extractor",
    [
        TemporalFeatures(fs=FS),
        NormFeatures(),
        SensorNormFeatures(channel_names=NAMES, orders=(1, 2, "inf")),
        PeakFeatures(fs=FS),
        FilterBankFeatures(fs=FS),
        CepstralFeatures(fs=FS, scale="mel"),
        WaveletFeatures(),
        ComplexityFeatures(),
        EMDFeatures(fs=FS, n_imfs=2),
    ],
    ids=lambda e: type(e).__name__,
)
def test_extractor_shapes_and_names(extractor, sines):
    F = extractor.fit_transform(sines)
    names = extractor.get_feature_names_out()
    assert F.shape == (10, len(names))
    assert np.isfinite(F).all()
    assert len(set(names)) == len(names)
