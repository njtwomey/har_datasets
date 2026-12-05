from __future__ import annotations

import json

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline

from har_datasets.core.component import Component, import_target, target_path
from har_datasets.features import SpectralFeatures, StatisticalFeatures


def test_from_json_with_nesting_and_context():
    spec = Component.model_validate_json(
        json.dumps(
            {
                "class": "sklearn.pipeline.Pipeline",
                "params": {
                    "steps": [
                        ["features", {"class": "har_datasets.features.SpectralFeatures"}],
                        ["clf", {"class": "sklearn.ensemble.RandomForestClassifier", "params": {"n_estimators": 7}}],
                    ]
                },
            }
        )
    )
    model = spec.build_as(Pipeline, fs=25.0, random_state=3)
    features, clf = model.steps[0][1], model.steps[1][1]
    assert isinstance(features, SpectralFeatures) and features.fs == 25.0  # injected
    assert clf.n_estimators == 7 and clf.random_state == 3
    assert json.loads(spec.model_dump_json())["class"] == "sklearn.pipeline.Pipeline"


def test_from_object_roundtrip():
    original = make_pipeline(
        FeatureUnion([("s", StatisticalFeatures(statistics=["mean", "std"])), ("f", SpectralFeatures(fs=50))]),
        RandomForestClassifier(n_estimators=11, max_depth=4),
    )
    spec = Component.from_object(original, name="mine")
    again = Component.model_validate_json(spec.model_dump_json())
    assert again == spec and again.label == "mine"
    rebuilt = again.build_as(Pipeline)
    assert rebuilt.get_params()["randomforestclassifier__max_depth"] == 4
    assert rebuilt.get_params()["featureunion__s__statistics"] == ["mean", "std"]
    # defaults are omitted, so specs stay short
    assert "criterion" not in json.dumps(spec.model_dump(mode="json"))


def test_search_as_component():
    search = GridSearchCV(RandomForestClassifier(), {"max_depth": [2, 4]}, cv=GroupKFold(n_splits=2))
    rebuilt = Component.from_object(search).build_as(GridSearchCV)
    assert isinstance(rebuilt.cv, GroupKFold) and rebuilt.param_grid == {"max_depth": [2, 4]}


def test_paths_and_errors():
    assert target_path(RandomForestClassifier) == "sklearn.ensemble.RandomForestClassifier"
    assert import_target("sklearn.ensemble:RandomForestClassifier") is RandomForestClassifier
    with pytest.raises(ValueError):
        import_target("nodots")
    with pytest.raises(TypeError, match="expected"):
        Component.of(RandomForestClassifier).build_as(Pipeline)
    with pytest.raises(TypeError, match="as data"):
        Component.of(RandomForestClassifier, class_weight=object())
