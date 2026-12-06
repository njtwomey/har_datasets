from __future__ import annotations

import json

import numpy as np
import pytest
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from har_datasets.core.cache import Cache
from har_datasets.core.fingerprint import derive
from har_datasets.evaluation.model_cache import count_loads, fit_key, fit_or_load, model_store, rows_digest, spec_json


def test_rows_digest_is_order_free():
    assert rows_digest(np.array([3, 1, 2])) == rows_digest(np.array([1, 2, 3]))
    assert rows_digest(np.array([1, 2])) != rows_digest(np.array([1, 2, 3]))


def test_fit_keys_are_the_ones_models_were_stored_under():
    """The runner's and fit_features' keys, as they were written before the helper was shared."""
    rows = np.array([5, 1, 3])
    spec = spec_json(LogisticRegression(C=2.0))
    assert spec is not None and '"C":2.0' in spec
    payload = json.dumps({"model": spec, "train_subjects": ["a", "b"], "train_rows": rows_digest(rows),
                          "sklearn": sklearn.__version__})  # fmt: skip
    assert fit_key("parent", spec, ["a", "b"], rows) == derive("parent", f"fit|{payload}")
    extractor = json.dumps({"extractor": spec, "train_subjects": ["a"], "train_rows": rows_digest(rows),
                            "sklearn": sklearn.__version__})  # fmt: skip
    assert fit_key("p", spec, ["a"], rows, kind="features-fit", role="extractor") == derive(
        "p", f"features-fit|{extractor}"
    )
    assert fit_key(None, spec, ["a"], rows) is None and fit_key("p", None, ["a"], rows) is None
    assert fit_key("p", spec, ["a"], rows) != fit_key("p", spec, ["a"], rows[:2])


def test_execution_parameters_do_not_change_model_keys():
    """EMD's ``n_jobs`` changes how features are computed, not what: the same features key, model spec and model key."""
    from har_datasets.core.component import Component
    from har_datasets.evaluation.inputs import _spec_key
    from har_datasets.features import EMDFeatures, StatisticalFeatures

    def model(n_jobs):
        return make_pipeline(EMDFeatures(fs=50.0, n_jobs=n_jobs), StandardScaler(), LogisticRegression())

    rows = np.arange(10)
    assert spec_json(model(1)) == spec_json(model(4)) == spec_json(model(-1))
    assert "n_jobs" not in spec_json(model(1))
    assert fit_key("data", spec_json(model(1)), ["a"], rows) == fit_key("data", spec_json(model(4)), ["a"], rows)
    one, four = (Component.from_object(EMDFeatures(fs=50.0, n_jobs=n)) for n in (1, 4))
    assert _spec_key("fp", one) == _spec_key("fp", four)  # the parent of every fold's model key
    assert _spec_key("fp", {"2s": one, "8s": "statistical"}) == _spec_key("fp", {"2s": four, "8s": "statistical"})
    assert _spec_key("fp", one) != _spec_key("fp", Component.from_object(EMDFeatures(fs=25.0, n_jobs=1)))
    # specs without execution parameters keep the keys they had
    plain = LogisticRegression(C=2.0)
    assert spec_json(plain) == Component.from_object(plain).model_dump_json()
    stats = Component.from_object(StatisticalFeatures())
    assert _spec_key("fp", stats) == derive("fp", stats)


def test_spec_json_of_what_cannot_be_described():
    assert spec_json(lambda X: X) is None


def test_fit_or_load(tmp_path):
    fits = []

    def fit():
        fits.append(1)
        return DummyClassifier().fit([[0], [1]], ["a", "b"])

    fitted, seconds, loaded = fit_or_load(None, "key", fit, what="model")
    assert isinstance(fitted, DummyClassifier) and seconds >= 0 and not loaded
    plain = Cache(tmp_path / "plain")  # stores no models: the key is ignored
    assert fit_or_load(plain, "key", fit, what="model")[2] is False and plain.get_model("key") is None
    cache = Cache(tmp_path / "models", models=True)
    _, first, loaded = fit_or_load(cache, "key", fit, what="model", meta={"fold": 3})
    assert not loaded and len(fits) == 3
    again, recorded, loaded = fit_or_load(cache, "key", fit, what="model")
    assert loaded and len(fits) == 3 and isinstance(again, DummyClassifier)
    assert recorded == pytest.approx(first)  # the fit time recorded when it was stored
    assert fit_or_load(cache, None, fit, what="model")[2] is False and len(fits) == 4


def test_model_store_and_counting(tmp_path):
    assert model_store(None) is None and model_store(Cache(tmp_path / "a")) is None
    cache = Cache(tmp_path / "b", models=True)
    store = model_store(cache)
    assert store is not None and store is not cache and store.directory == cache.directory and store.models
    count_loads(cache, [True, False, None, True])
    assert (cache.hits, cache.misses) == (2, 1)
    count_loads(None, [True])
