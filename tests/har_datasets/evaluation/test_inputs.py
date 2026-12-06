from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import har_datasets as hd
from har_datasets.core.component import Component
from har_datasets.evaluation import inputs
from har_datasets.evaluation.inputs import feature_params, resolve, select_rows, stateless_prefix
from har_datasets.features import SpectralFeatures, StatisticalFeatures
from har_datasets.features.compute import compute_features
from har_datasets.flows import Flow, Window


def test_feature_params():
    assert feature_params(None) == frozenset()
    assert feature_params({"C": [1.0], "features__standardscaler__with_mean": [True]}) == {"standardscaler__with_mean"}
    assert feature_params([{"features__a": [1]}, {"features__b__c": [2], "d": [3]}]) == {"a", "b__c"}


def test_select_rows_cuts_only_a_matrix_of_every_window():
    F, rows = np.arange(10).reshape(5, 2), np.array([0, 3])
    np.testing.assert_array_equal(select_rows(F, 5, rows), F[rows])
    assert select_rows(F, 6, rows) is F  # another length: resolve() reports it
    assert select_rows("statistical", 5, rows) == "statistical"


def test_stateless_prefix():
    pipe = make_pipeline(StatisticalFeatures(), StandardScaler(), PCA(2))
    head, rest = stateless_prefix(pipe)
    assert isinstance(head, StatisticalFeatures) and isinstance(rest, Pipeline)
    assert [name for name, _ in rest.steps] == ["standardscaler", "pca"]
    assert [name for name, _ in pipe.steps] == ["statisticalfeatures", "standardscaler", "pca"]  # not changed
    union = make_pipeline(make_union(StatisticalFeatures(), SpectralFeatures(fs=50.0)), StandardScaler())
    head, rest = stateless_prefix(union, {"standardscaler__with_mean"})  # tuned after the prefix: still peeled
    assert isinstance(head, FeatureUnion) and isinstance(rest, Pipeline) and len(rest.steps) == 1
    # a tuned step, and everything after it, stays per fold; so does a pipeline that is all stateless or all stateful
    assert stateless_prefix(pipe, {"statisticalfeatures__x"}) == (None, pipe)
    assert stateless_prefix(pipe, {"memory"}) == (None, pipe)  # the pipeline's own parameter
    stateless = make_pipeline(StatisticalFeatures())
    assert stateless_prefix(stateless) == (None, stateless)
    stateful = make_pipeline(FunctionTransformer(np.abs), StatisticalFeatures())  # not this package's extractor
    assert stateless_prefix(stateful) == (None, stateful)
    scaler = StandardScaler()
    assert stateless_prefix(scaler) == (None, scaler)


def test_resolve_computes_the_stateless_prefix_once(dataset):
    windows = Flow(window=Window(size=2.0, step=1.0))(dataset)
    pipe = make_pipeline(StatisticalFeatures(), StandardScaler())
    resolved = resolve(windows, pipe, None)
    F, _ = compute_features(windows, Component.from_object(StatisticalFeatures()))
    assert resolved.precomputed and resolved.X.dtype == np.float32
    np.testing.assert_array_equal(resolved.X, F)
    rest = resolved.transformer  # a pipeline still, so a grid names its steps as before
    assert isinstance(rest, Pipeline) and [name for name, _ in rest.steps] == ["standardscaler"]
    assert resolved.data_key is not None
    assert resolved.data_key != windows.fingerprint  # the features' provenance: their key, not the windows'
    tuned = resolve(windows, pipe, None, tuned={"statisticalfeatures__x"})
    assert tuned.transformer is pipe and tuned.X is windows.X and not tuned.precomputed
    assert resolve(windows, "statistical", None).transformer is None  # wholly stateless: a plain matrix
    deployable = resolve(windows, pipe, None, deployable=True)  # fit() keeps the whole pipeline for new windows
    assert deployable.transformer is pipe and deployable.X is windows.X


def test_multiscale_windows_peel_on_the_scale_the_pipeline_sees(dataset):
    from har_datasets.transforms import make_multiscale_windows

    w = make_multiscale_windows(dataset, 1.0, [1, 4])
    resolved = resolve(w, make_pipeline(SpectralFeatures(fs=w.fs), StandardScaler()), None)
    F, _ = compute_features(w.view(w.scale), Component.from_object(SpectralFeatures(fs=w.fs)))
    np.testing.assert_array_equal(resolved.X, F)


@pytest.mark.parametrize("grid", [None, {"C": [0.1, 1.0]}])
def test_peeling_gives_the_per_fold_result(windows, monkeypatch, grid):
    """The prefix computed once gives what fitting the whole pipeline per fold (and per candidate) gives.

    The same labels and tuned parameters; probabilities within float32 tolerance (the prefix is computed, and cached,
    as float32 features, like any precomputed features; inside a pipeline it stays float64).
    """
    features = make_pipeline(StatisticalFeatures(), StandardScaler())
    model = LogisticRegression(max_iter=500)
    kw = {"features": features, "strategy": "kfold-2", "grid_search": grid, "inner_splits": 2, "n_jobs": 1}
    peeled = hd.fit_evaluate(windows, model, **kw)
    monkeypatch.setattr(inputs, "stateless_prefix", lambda transformer, tuned=(): (None, transformer))
    whole = hd.fit_evaluate(windows, model, **kw)
    proba = [c for c in peeled.predictions if c.startswith("proba__")]
    pd.testing.assert_frame_equal(peeled.predictions.drop(columns=proba), whole.predictions.drop(columns=proba))
    np.testing.assert_allclose(peeled.predictions[proba], whole.predictions[proba], atol=1e-4)
    assert [f.best_params for f in peeled.report.folds] == [f.best_params for f in whole.report.folds]
    assert peeled.report.pooled.overall.accuracy == whole.report.pooled.overall.accuracy
