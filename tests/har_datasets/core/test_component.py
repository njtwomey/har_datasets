from __future__ import annotations

import inspect
import json

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline

from har_datasets.core.component import Component, import_target, reference, source_hash, target_path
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


def test_non_finite_parameters_survive_json():
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge

    spec = Component.from_object(make_pipeline(SimpleImputer(), LogisticRegression()))
    again = Component.model_validate_json(spec.model_dump_json())
    assert again == spec
    model = again.build_as(Pipeline)
    imputer = model.steps[0][1]
    assert isinstance(imputer.missing_values, float) and np.isnan(imputer.missing_values)
    X, y = np.array([[1.0, np.nan], [2.0, 3.0], [np.nan, 4.0], [5.0, 6.0]]), [0, 1, 0, 1]
    model.fit(X, y)  # failed with missing_values=None after a JSON round trip
    inf = Component.of(Ridge, alpha=float("inf"))
    assert '"alpha":"Infinity"' in inf.model_dump_json()
    assert inf.model_dump_json() != Component.of(Ridge, alpha=None).model_dump_json()
    assert Component.model_validate_json(inf.model_dump_json()).build_as(Ridge).alpha == float("inf")
    nan = Component.of(SimpleImputer, missing_values=np.float64("nan"))
    assert nan == Component.model_validate_json(nan.model_dump_json())  # NaN parameters compare equal


def test_from_object_treats_nan_defaults_as_defaults():
    from sklearn.impute import SimpleImputer

    assert Component.from_object(SimpleImputer()).params == {}  # missing_values=nan is the default


def _double(x):
    """A module-level function: it has an import path."""
    return 2 * x


class _Outer:
    class Inner:
        """A nested class: importable as module:Outer.Inner."""


def test_references_are_import_paths_that_import_back():
    assert reference(_double) == f"{__name__}._double"
    assert import_target(reference(_double)) is _double
    assert reference(_Outer.Inner) == f"{__name__}:_Outer.Inner"
    assert import_target(reference(_Outer.Inner)) is _Outer.Inner
    assert reference(RandomForestClassifier) == "sklearn.ensemble.RandomForestClassifier"
    with pytest.raises(TypeError, match="lambda"):
        reference(lambda x: x)

    def local(x):
        return x

    with pytest.raises(TypeError, match="inside a function"):
        reference(local)
    with pytest.raises(TypeError, match="instance of RandomForestClassifier"):
        reference(RandomForestClassifier())
    with pytest.raises(TypeError, match="no import path"):
        reference(3)


def test_functions_and_classes_as_parameters_round_trip():
    from sklearn.preprocessing import FunctionTransformer

    spec = Component.from_object(make_pipeline(FunctionTransformer(func=_double)))
    text = spec.model_dump_json()
    assert f'{{"ref":"{__name__}._double"}}' in text
    built = Component.model_validate_json(text).build()
    assert built.steps[0][1].func is _double
    assert Component.of(GridSearchCV, estimator=RandomForestClassifier(), param_grid={}).build() is not None
    with pytest.raises(TypeError, match="lambda"):
        Component.from_object(FunctionTransformer(func=lambda x: x))


def test_source_hash_of_a_class_without_source_follows_its_methods():
    def make(body: str) -> type:
        namespace: dict[str, object] = {}
        source = f"class Net:\n    width = 4\n    def forward(self, x):\n        return {body}\n"
        exec(source, namespace)  # no source file
        return namespace["Net"]  # type: ignore[return-value]

    a, same, other = make("x + 1"), make("x + 1"), make("[y for y in x]")
    with pytest.raises((OSError, TypeError)):
        inspect.getsource(a)  # as for a class defined in a notebook before Python 3.13
    assert source_hash(a) == source_hash(same) != source_hash(other)
    assert source_hash(a) != source_hash(make("x + 2"))


def test_cache_keys_follow_referenced_and_notebook_code(monkeypatch):
    import sys
    import types

    from sklearn.preprocessing import FunctionTransformer

    from har_datasets.features.compute import key_spec

    keyed = key_spec(Component.from_object(FunctionTransformer(func=_double))).model_dump_json()
    assert '"code":' in keyed  # the reference carries its source's hash ...
    assert (
        '"code"' not in Component.from_object(FunctionTransformer(func=_double)).model_dump_json()
    )  # ... in keys only
    main = types.ModuleType("__main__")
    notebook = type("Notebook", (), {"__init__": lambda self, k=1: None, "get_params": lambda self, deep=True: {}})
    notebook.__module__, notebook.__qualname__ = "__main__", "Notebook"
    main.Notebook = notebook  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "__main__", main)
    assert '"__code__"' in key_spec(Component(target="__main__.Notebook")).model_dump_json()
    assert '"__code__"' not in key_spec(Component.of(RandomForestClassifier)).model_dump_json()
