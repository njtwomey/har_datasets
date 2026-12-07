from __future__ import annotations

import importlib

import numpy as np
import pytest
from sklearn.pipeline import FeatureUnion

from har_datasets import features as F
from har_datasets.features import (
    EXTRACTORS,
    PRESETS,
    Extractor,
    FeatureSet,
    make_features,
    preset,
)
from har_datasets.features.complexity import COMPLEXITY_FEATURES
from har_datasets.features.temporal import TEMPORAL_FEATURES

FS = 50.0
NAMES = [f"wrist.acc.{a}" for a in "xyz"] + [f"wrist.gyro.{a}" for a in "xyz"]


def test_presets_and_union(noise):
    union = F.make_features("hand_crafted", fs=50)
    assert isinstance(union, FeatureUnion)
    out = union.fit_transform(noise)
    assert out.shape[1] == len(union.get_feature_names_out())
    with pytest.raises(KeyError):
        F.make_features("nope", fs=50)
    with pytest.raises(ValueError, match="Expected windows"):
        F.Flatten().fit(noise[0])


def test_feature_set_roundtrip_and_presets(sines):
    spec = FeatureSet(extractors=[Extractor(kind="temporal"), Extractor(kind="wavelet", params={"wavelet": "sym4"})])
    again = FeatureSet.model_validate_json(spec.model_dump_json())
    assert again == spec
    union = again.build(fs=FS, channel_names=NAMES)
    assert isinstance(union, FeatureUnion)
    assert union.fit_transform(sines).shape[0] == 10
    assert set(PRESETS) >= {"hand_crafted", "comprehensive", "wavelet", "emd"}
    assert set(EXTRACTORS) >= {"peaks", "filterbank", "cepstral", "complexity", "norms"}
    F = make_features("comprehensive", fs=FS, channel_names=NAMES).fit_transform(sines)
    assert np.isfinite(F).all()
    with pytest.raises(KeyError):
        Extractor(kind="nope").build(fs=FS)


@pytest.mark.parametrize(
    "kind",
    ["temporal", "peaks", "spectral", "filterbank", "cepstral", "emd", "autocorrelation", "poincare", "recurrence",
     "waveform"],
)  # fmt: skip
def test_extractors_that_measure_time_need_the_sampling_rate(kind):
    with pytest.raises(ValueError, match="sampling rate"):
        Extractor(kind=kind).build()
    assert Extractor(kind=kind).build(fs=25).fs == 25
    assert Extractor(kind=kind, params={"fs": 10}).build(fs=25).fs == 10
    with pytest.raises(TypeError, match="fs"):
        EXTRACTORS[kind]()


def test_presets_without_the_sampling_rate():
    with pytest.raises(ValueError, match="'temporal' extractor needs"):
        make_features("hand_crafted")
    assert len(make_features("statistical").transformer_list) == 1  # needs no rate


def _heterogeneous(seed: int = 0) -> np.ndarray:
    """Windows of very different scales, trends and smoothness, so only truly repeated columns correlate fully."""
    rng = np.random.default_rng(seed)
    n = 300
    walk = rng.standard_normal((n, 6, 128)).cumsum(axis=2) * rng.uniform(0, 0.5, (n, 6, 1))
    noise = rng.standard_normal((n, 6, 128)) * 10 ** rng.uniform(-2, 1, (n, 6, 1))
    return walk + noise + rng.uniform(-10, 10, (n, 6, 1))


@pytest.mark.parametrize("preset", ["hand_crafted", "comprehensive", "nonlinear"])
def test_presets_leave_out_repeated_columns(preset):
    X = _heterogeneous()
    union = make_features(preset, fs=FS, channel_names=NAMES).fit(X)
    names = [str(n) for n in union.get_feature_names_out()]
    out = union.transform(X)
    repeated = ("__hjorth_activity", "__l2_norm", "__waveform_length", "__petrosian_fd")
    assert not [n for n in names if n.endswith(repeated)]
    varying = out.std(axis=0) > 1e-9
    corr = np.corrcoef(out[:, varying].T)
    np.fill_diagonal(corr, 0)
    i, j = np.unravel_index(np.abs(corr).argmax(), corr.shape)
    kept = np.array(names)[varying]
    assert np.abs(corr).max() < 1 - 1e-6, f"{kept[i]} repeats {kept[j]}"
    # the single-family presets keep every column of their family
    assert PRESETS["temporal"].extractors[0].params == {} and len(TEMPORAL_FEATURES) == 12
    assert len(make_features("complexity").fit(X).get_feature_names_out()) == 6 * len(COMPLEXITY_FEATURES)


def test_presets_live_with_the_spec():
    from har_datasets.features import spec

    assert tuple(PRESETS) == spec.FEATURE_SETS
    assert F.make_features is spec.make_features
    assert preset("hand_crafted") is PRESETS["hand_crafted"]
    with pytest.raises(KeyError, match=r"available: .*hand_crafted"):
        preset("nope")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("har_datasets.features.presets")
