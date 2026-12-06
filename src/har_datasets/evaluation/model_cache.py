"""Fitted models in the cache: one key scheme and one fit-or-load step for everything fitted per fold.

With ``Cache(models=True)`` a model fitted on some training windows is stored under a key derived from the key of
what it was fitted on (the data), what it is (its component spec) and which windows it saw (their subjects and a
digest of their rows: explicit splits can share training subjects but not training windows). An identical fit later
loads it instead. :func:`~har_datasets.fit_evaluate` stores every fold's classifier this way, and
:func:`~har_datasets.evaluation.fit_features` every fold's feature extractor.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import cast

import numpy as np
import sklearn
from pydantic import JsonValue

from har_datasets.core.cache import Cache
from har_datasets.core.component import Component
from har_datasets.core.fingerprint import derive
from har_datasets.core.persistence import read_manifest
from har_datasets.features.compute import key_spec
from har_datasets.logging import logger


def rows_digest(rows: np.ndarray) -> str:
    """A short digest of a set of row indices (order-free): which windows a model was fitted on, for cache keys."""
    return hashlib.sha256(np.sort(np.asarray(rows, dtype=np.int64)).tobytes()).hexdigest()[:16]


def spec_json(obj: object) -> str | None:
    """``obj`` as component JSON, its identity in cache keys; None if it is not describable as data.

    Feature extractors' execution parameters (such as EMD's ``n_jobs``), at any depth, are left out, as in the
    feature cache: they change how the features are computed, never what the fitted object is.
    """
    try:
        return key_spec(Component.from_object(obj)).model_dump_json()
    except TypeError:
        logger.debug("{} is not describable as data: its fitted folds are not cached", type(obj).__name__)
        return None


def fit_key(
    parent: str | None,
    spec: str | None,
    train_subjects: Sequence[str],
    train_rows: np.ndarray,
    *,
    kind: str = "fit",
    role: str = "model",
) -> str | None:
    """Cache key of ``spec`` fitted on rows ``train_rows`` (of subjects ``train_subjects``) of the data ``parent``.

    Args:
        parent: Key of what it is fitted on (windows or features); None when that has no provenance.
        spec: The unfitted object's component JSON (:func:`spec_json`); None when it is not describable.
        train_subjects: The training subjects, sorted.
        train_rows: The training rows (in any order).
        kind: What is fitted (``"fit"`` for classifiers, ``"features-fit"`` for feature extractors).
        role: Name of the spec in the key (``"model"`` or ``"extractor"``).

    Returns:
        The key, or None if the fit cannot be cached.
    """
    if parent is None or spec is None:
        return None
    payload = json.dumps({
        role: spec, "train_subjects": list(train_subjects), "train_rows": rows_digest(train_rows),
        "sklearn": sklearn.__version__,
    })  # fmt: skip
    return derive(parent, f"{kind}|{payload}")


def model_store(cache: Cache | None) -> Cache | None:
    """The model store of ``cache`` for folds fitted in other processes (None unless it stores models).

    The same directory on disk, without the in-memory level: that holds windows and feature matrices, which would
    otherwise be copied to every process. Models are only ever stored on disk.
    """
    if cache is None or not cache.models:
        return None
    return Cache(cache.directory, models=True, memory_items=0)


def count_loads(cache: Cache | None, loaded: Sequence[bool | None]) -> None:
    """Count model-cache hits (True) and misses (False) of folds fitted with :func:`model_store` in ``cache``."""
    if cache is None:
        return
    cache.hits += sum(1 for x in loaded if x is True)
    cache.misses += sum(1 for x in loaded if x is False)


def fit_or_load[T](
    cache: Cache | None,
    key: str | None,
    fit: Callable[[], T],
    *,
    what: str,
    meta: Mapping[str, JsonValue] | None = None,
) -> tuple[T, float, bool]:
    """The fitted object stored under ``key``, or else ``fit()``, which is then stored under ``key``.

    Nothing is loaded or stored without a key, or unless the cache stores models (``Cache(models=True)``).

    Args:
        cache: The cache.
        key: From :func:`fit_key`.
        fit: Fits and returns a new object.
        what: Names the object in log messages (``"fold 3: fitted model"``).
        meta: Stored with the object (its fit time is added).

    Returns:
        ``(fitted, fit seconds, loaded)``: a loaded object's fit time is the one recorded when it was stored.
    """
    if cache is None or not cache.models:
        key = None
    if cache is not None and key is not None and (stored := cache.get_model(key)) is not None:
        recorded = read_manifest(cache.model_path(key)).get("meta")
        seconds = recorded.get("fit_seconds") if isinstance(recorded, dict) else None
        logger.info("{} loaded from the cache", what)
        return cast("T", stored), float(seconds) if isinstance(seconds, int | float) else 0.0, True
    t0 = time.perf_counter()
    fitted = fit()
    seconds = time.perf_counter() - t0
    if cache is not None and key is not None:
        cache.put_model(key, fitted, meta={**(meta or {}), "fit_seconds": seconds})
    return fitted, seconds, False
