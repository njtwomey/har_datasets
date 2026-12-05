from __future__ import annotations

import pytest
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

import har_datasets as hd
from har_datasets.features import StatisticalFeatures
from har_datasets.models import BASELINES, build_model


@pytest.mark.parametrize("name", ["rf_hand_crafted", "logreg_hand_crafted", "logreg_ecdf", "et_hand_crafted"])
def test_feature_baselines_learn(windows, name):
    model = build_model(name, fs=windows.fs, channel_names=windows.channel_names)
    res = hd.fit_evaluate(windows, model, strategy="kfold-2")
    summary = res.summary()
    assert summary.loc["accuracy", "mean"] > 0.9
    assert {"log_loss", "auroc_macro", "ece", "f1_weighted", "mcc"} <= set(summary.index)
    assert len(res.predictions) == len(windows)
    assert res.probabilities is not None and res.probabilities.shape == (len(windows), 3)
    assert res.confusion_matrix().shape == (3, 3)
    assert set(res.per_class().index) == {"walking", "sitting", "running"}


def test_build_model_inputs(windows):
    assert {"rf_hand_crafted", "fcn"} <= set(BASELINES)
    with pytest.raises(KeyError, match="baselines"):
        build_model("nope")
    own = make_pipeline(StatisticalFeatures(), RandomForestClassifier(n_estimators=5))
    clone = build_model(own)
    assert clone is not own and isinstance(clone, BaseEstimator)
    # fs is injected into the feature extractors, the seed into the classifier
    rf = build_model("rf_hand_crafted", fs=windows.fs, seed=7)
    assert rf.steps[1][1].random_state == 7
    spectral = dict(rf.steps[0][1].transformer_list)["spectral"]
    assert spectral.fs == windows.fs
