from __future__ import annotations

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
)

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
