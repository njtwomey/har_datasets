from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

import har_datasets as hd
from har_datasets.core.info import imu
from har_datasets.core.windows import Windows
from har_datasets.features import StatisticalFeatures
from har_datasets.models import BASELINES, build_model

#: two activities that differ only in rhythm (the same amplitude, so the same distribution of values), and rest
RHYTHM = {"slow": 1.5, "fast": 4.0, "rest": 0.0}


@pytest.fixture(scope="module")
def rhythms():
    """Windows where the baselines differ: ``slow`` and ``fast`` share their distribution of values.

    Per subject, gains and noise vary; within a window the phase is random. Features that see frequencies
    (``hand_crafted``) separate all three activities; the empirical distribution (``ecdf``) cannot tell ``slow`` from
    ``fast`` beyond chance, and only knows rest.
    """
    rng = np.random.default_rng(0)
    fs, n_samples, per_class = 50.0, 128, 30
    t = np.arange(n_samples) / fs
    X, y, subjects, sessions, start = [], [], [], [], []
    for subject in range(6):
        gain = rng.uniform(0.7, 1.3, size=(3, 1))
        for session in range(2):
            for i, label in enumerate(np.repeat(list(RHYTHM), per_class)):
                phase = rng.uniform(0, 2 * np.pi)
                wave = np.sin(2 * np.pi * RHYTHM[label] * t + phase) if RHYTHM[label] else np.zeros(n_samples)
                X.append(gain * wave + 0.25 * rng.standard_normal((3, n_samples)))
                y.append(label)
                subjects.append(f"s{subject}")
                sessions.append(subject * 2 + session)
                start.append(i * n_samples / fs)
    return Windows(
        X=np.asarray(X, np.float32), y=np.asarray(y), subjects=np.asarray(subjects),
        sessions=np.asarray(sessions, np.int32), start=np.asarray(start), purity=np.ones(len(y)), fs=fs,
        channels=tuple(imu("wrist", modalities=("acc",))), classes=tuple(RHYTHM), dataset="rhythms",
    )  # fmt: skip


@pytest.fixture(scope="module")
def results(rhythms):
    """Each feature baseline, evaluated on the same subject folds."""
    folds = hd.Folds.make(rhythms, "kfold-3")
    out = {}
    for name in ["rf_hand_crafted", "et_hand_crafted", "logreg_hand_crafted", "logreg_ecdf"]:
        model = build_model(name, fs=rhythms.fs, channel_names=rhythms.channel_names)
        out[name] = hd.fit_evaluate(rhythms, model, strategy=folds, n_jobs=1)
    return out


@pytest.mark.parametrize("name", ["rf_hand_crafted", "et_hand_crafted", "logreg_hand_crafted"])
def test_features_that_see_rhythm_tell_every_activity_apart(results, rhythms, name):
    res = results[name]
    summary = res.summary()
    assert summary.loc["accuracy", "mean"] > 0.95
    assert {"log_loss", "auroc_macro", "ece", "f1_weighted", "mcc"} <= set(summary.index)
    assert len(res.predictions) == len(rhythms)
    assert res.probabilities is not None and res.probabilities.shape == (len(rhythms), 3)
    assert set(res.per_class().index) == set(RHYTHM)


def test_the_value_distribution_cannot_tell_rhythms_apart(results):
    """ECDF features know rest from movement, but confuse the slow and fast activities (same values, other order)."""
    ecdf = results["logreg_ecdf"]
    cm = ecdf.confusion_matrix().loc[["slow", "fast", "rest"], ["slow", "fast", "rest"]].to_numpy()
    recall = np.diag(cm) / cm.sum(1)
    assert recall[2] > 0.95  # rest
    assert cm[0, 1] + cm[1, 0] > 0.25 * cm[:2].sum()  # many movement windows go to the other rhythm
    accuracy = {name: r.report.pooled.overall.accuracy for name, r in results.items()}
    assert accuracy["logreg_ecdf"] < 0.85 < min(accuracy[n] for n in accuracy if n != "logreg_ecdf")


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
