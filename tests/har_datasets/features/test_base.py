from __future__ import annotations

import warnings

import numpy as np
import pytest

from har_datasets import features as F
from har_datasets.features import (
    EXTRACTORS,
    CepstralFeatures,
    ComplexityFeatures,
    EMDFeatures,
    FilterBankFeatures,
    NormFeatures,
    PeakFeatures,
    SensorNormFeatures,
    TemporalFeatures,
    WaveletFeatures,
    WindowFeatures,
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


@pytest.mark.parametrize("kind", sorted(EXTRACTORS))
@pytest.mark.parametrize("chunk_windows", [1, 3, 7])
def test_chunked_transform_is_identical(kind, chunk_windows, monkeypatch):
    rng = np.random.default_rng(1)
    X = rng.standard_normal((23, 6, 64)).astype(np.float32)
    X[4] = 0.0  # a constant window (zero variance)
    X[9, 2] = 5.0  # a constant channel
    extractor = F.Extractor(kind=kind).build(fs=FS, channel_names=NAMES)
    monkeypatch.setattr(WindowFeatures, "chunk_bytes", None)
    whole = extractor.fit_transform(X)
    monkeypatch.setattr(WindowFeatures, "chunk_bytes", chunk_windows * 6 * 64 * 8)
    assert extractor._chunk_windows(6, 64) == chunk_windows
    chunked = extractor.fit_transform(X)
    np.testing.assert_array_equal(chunked, whole)
    # and each window's features do not depend on the other windows transformed with it
    np.testing.assert_array_equal(extractor.transform(X[5:6]), whole[5:6])


def test_transform_accepts_float32_without_modifying_input(noise):
    X = noise.astype(np.float32)
    before = X.copy()
    out = F.Flatten().fit_transform(X)
    assert out.dtype == np.float64
    out[:] = np.nan
    np.testing.assert_array_equal(X, before)
    assert F.StatisticalFeatures().fit(X).transform(X[:0]).shape == (0, 4 * 20)
    with pytest.raises(ValueError):
        F.StatisticalFeatures().fit(X[0])


def test_correlation_matches_numpy(noise):
    out = F.CorrelationFeatures().fit_transform(noise)
    iu = np.triu_indices(noise.shape[1], k=1)
    expected = np.stack([np.corrcoef(w)[iu] for w in noise])
    np.testing.assert_allclose(out, expected, atol=1e-12)


@pytest.mark.parametrize(
    "extractor",
    [
        F.Flatten(),
        F.StatisticalFeatures(),
        F.SpectralFeatures(fs=FS),
        F.WaveletFeatures(),
        F.AutocorrelationFeatures(fs=FS, lags=(1.0, 2.0)),
    ],
    ids=lambda e: type(e).__name__,
)
def test_transform_refuses_windows_of_another_shape(extractor):
    extractor.fit(np.zeros((2, 3, 128)))
    with pytest.raises(ValueError, match="3 channels x 128 samples, got 3 x 64"):
        extractor.transform(np.zeros((2, 3, 64)))
    with pytest.raises(ValueError, match="got 4 x 128"):
        extractor.transform(np.zeros((2, 4, 128)))


def test_non_finite_features_are_counted_and_zeroed():
    X = np.random.default_rng(0).standard_normal((4, 3, 64))
    extractor = F.StatisticalFeatures(statistics=["mean", "std", "max"]).fit(X)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # finite windows: no warning
        extractor.transform(X)
    X[1, 0, 5] = np.nan
    with pytest.warns(UserWarning, match="3 non-finite feature values in 1 of 4 windows, replaced by 0"):
        out = extractor.transform(X)
    np.testing.assert_array_equal(out[1, :3], 0.0)
    assert np.isfinite(out).all()
