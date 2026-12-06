"""Fingerprints: the content-addressed keys of every result the cache stores.

Every dataset loaded from the registry carries a ``fingerprint`` derived from its name, builder version and
pinned file hashes. Applying a declarative step derives the child's fingerprint as
``derive(parent, step) = hash(parent | step JSON)``, so the key of any intermediate result depends only on how
it was produced (a Merkle chain), not on when or by which flow. Consequences:

* two flows sharing a prefix of steps share the keys of that prefix, so the second resumes from the longest
  cached prefix instead of recomputing it;
* equal configurations hash equally: pydantic dumps defaults too, so ``Resample(fs=50)`` written two ways is the
  same step, and the key is taken from canonical JSON (dict keys sorted, and set-like lists such as a step's
  ``modalities`` sorted), so ``Select(modalities=["gyro", "acc"])`` and ``["acc", "gyro"]`` share a key;
* windows and feature matrices extend the same chain (``derive(steps_key, window)``,
  ``derive(windows_key, feature_set)``);
* with ``Cache(models=True)``, fitted models extend it too: ``derive(data_key, model spec + training windows)``,
  so an identical fit on identical data and the same fold is loaded instead of repeated (see
  :mod:`har_datasets.core.persistence`).

Results of ad-hoc code (calling ``ds.select(...)`` directly, say) carry no fingerprint and are never
cached, so a stale hit cannot happen. Every key mixes in the package version and :data:`CACHE_VERSION`, so
upgrading the package never reuses results computed by another version; bump :data:`CACHE_VERSION` when a
transform's semantics change between releases.

This module imports nothing from the package (and only the standard library), so every layer can derive keys
without import cycles; :mod:`har_datasets.core.cache` stores what the keys name.
"""

from __future__ import annotations

import hashlib
import json
import math
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from pydantic import SerializationInfo

#: mixed into every key; bump to invalidate all caches when transform semantics change
CACHE_VERSION = "2"
#: context passed to ``model_dump_json`` when a key is derived: models may add what their key needs (``Apply`` adds a
#: hash of its function's source) and sort set-like lists
FINGERPRINT_CONTEXT = {"fingerprint": True}


def package_version() -> str:
    """The installed version of the package (``"0.0.0"`` for a copy that is not installed)."""
    try:
        return version("har-datasets")
    except PackageNotFoundError:  # pragma: no cover - vendored copies
        return "0.0.0"


#: the package version mixed into every key (and ``har_datasets.__version__``)
PACKAGE_VERSION = package_version()


class Spec(Protocol):
    """What a key can be derived from besides a string: a pydantic model (anything with ``model_dump_json``)."""

    def model_dump_json(self, *, context: Any | None = None) -> str:  # noqa: ANN401 - pydantic's own signature
        """The model as JSON."""
        ...


def canonical_json(spec: Spec) -> str:
    """The JSON a key is derived from: dumped with :data:`FINGERPRINT_CONTEXT`, keys sorted, no spaces.

    Example:
        >>> from pydantic import BaseModel
        >>> class Spec(BaseModel):
        ...     b: dict[str, int]
        ...     a: int = 1
        >>> canonical_json(Spec(b={"y": 1, "x": 2}))
        '{"a":1,"b":{"x":2,"y":1}}'
    """
    data = json.loads(spec.model_dump_json(context=FINGERPRINT_CONTEXT))
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def derive(parent: str, spec: Spec | str) -> str:
    """Fingerprint of the result of applying ``spec`` to something with fingerprint ``parent``.

    The package version and :data:`CACHE_VERSION` are mixed in, so a new release never reuses old results.

    Args:
        parent: The input's fingerprint.
        spec: A pydantic model (hashed by its :func:`canonical_json`) or a string.

    Returns:
        A 20-character hex digest.

    Example:
        >>> derive("abc", "x") == derive("abc", "x") != derive("abd", "x")
        True
    """
    payload = spec if isinstance(spec, str) else canonical_json(spec)
    return hashlib.sha256(f"{CACHE_VERSION}|{PACKAGE_VERSION}|{parent}|{payload}".encode()).hexdigest()[:20]


def fingerprinting(info: SerializationInfo) -> bool:
    """Whether a model is being dumped to derive a key (with :data:`FINGERPRINT_CONTEXT`), from its serialiser."""
    return isinstance(info.context, dict) and bool(info.context.get("fingerprint"))


#: how non-finite floats are written in JSON (as pydantic writes them with ``ser_json_inf_nan="strings"``)
NON_FINITE = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


def non_finite_as_string(value: float) -> str | float:
    """``"NaN"``, ``"Infinity"`` or ``"-Infinity"`` for a non-finite float, else the float itself.

    Example:
        >>> non_finite_as_string(float("-inf")), non_finite_as_string(1.5)
        ('-Infinity', 1.5)
    """
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def json_floats(data: dict[str, Any]) -> dict[str, Any]:
    """``data`` (a dumped model) with every non-finite float, at any depth, written as a string (:data:`NON_FINITE`).

    JSON has no such numbers, and pydantic would otherwise write them as ``null`` (which reads back as another value,
    and gives ``Clip(high=inf)`` the key of ``Clip(high=None)``); pydantic reads the strings back as floats.

    Example:
        >>> json_floats({"high": float("inf"), "bands": [[0.5, float("nan")]]})
        {'high': 'Infinity', 'bands': [[0.5, 'NaN']]}
    """
    return {k: _json_value(v) for k, v in data.items()}


def _json_value(value: object) -> object:
    """One value of :func:`json_floats`."""
    if isinstance(value, float):
        return non_finite_as_string(value)
    if isinstance(value, list):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    return value
