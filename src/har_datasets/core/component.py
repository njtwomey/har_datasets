"""Objects as data: any Python object (typically a scikit-learn estimator) as an import path plus parameters.

A :class:`Component` is how models and other configurable objects appear in configs, experiment records and
cache keys. It is deliberately generic. The target can be any importable class or factory function, including
your own, and parameters may themselves be components (written ``{"class": ..., "params": ...}``), so
pipelines, feature unions and hyper-parameter searches nest naturally::

    {
        "class": "sklearn.pipeline.Pipeline",
        "params": {
            "steps": [
                ["features", {"class": "har_datasets.features.StatisticalFeatures"}],
                ["clf", {"class": "sklearn.ensemble.RandomForestClassifier", "params": {"n_estimators": 500}}],
            ]
        },
    }

You rarely write that by hand. :meth:`Component.from_object` turns an estimator built in Python into a spec,
and :meth:`Component.of` builds one from a class and keyword arguments.

While building, context values (``fs``, ``channel_names``, ``random_state``) are passed to every target that
accepts them and was not given them explicitly, so feature extractors pick up the windows' sampling rate and
estimators the experiment's seed.

Non-finite numbers are written as the strings ``"NaN"``, ``"Infinity"`` and ``"-Infinity"`` (JSON has no such
numbers) and turned back into floats when the component is built, so ``SimpleImputer()`` (whose
``missing_values`` is NaN) survives a trip through JSON.

Configs can import arbitrary code: treat them like code.
"""

from __future__ import annotations

import importlib
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from har_datasets.core.fingerprint import NON_FINITE, json_floats, non_finite_as_string

type Target = Callable[..., object]
#: values that can be injected while building (``fs``, ``channel_names``, ``random_state``, ...)
type ContextValue = float | int | str | bool | Sequence[str] | None


def import_target(path: str) -> Target:
    """Import ``"package.module.Name"`` (or ``"package.module:Name"``).

    Raises:
        ValueError: If the path has no module part.
        TypeError: If the object is not callable.
    """
    module, _, name = path.replace(":", ".").rpartition(".")
    if not module:
        raise ValueError(f"{path!r} is not a dotted import path")
    obj = getattr(importlib.import_module(module), name)
    if not callable(obj):
        raise TypeError(f"{path} is not callable")
    return obj  # type: ignore[no-any-return]


def target_path(obj: Target) -> str:
    """Shortest public import path of a class or function (``sklearn.ensemble.RandomForestClassifier``)."""
    module, name = obj.__module__, obj.__qualname__
    parts = module.split(".")
    for i in range(1, len(parts) + 1):
        prefix = ".".join(parts[:i])
        if any(p.startswith("_") for p in parts[:i]):
            break
        try:
            if getattr(importlib.import_module(prefix), name, None) is obj:
                return f"{prefix}.{name}"
        except ImportError:  # pragma: no cover - defensive
            continue
    return f"{module}.{name}"


def _accepted(target: Target) -> set[str] | None:
    """Keyword names the target accepts (None if it takes ``**kwargs``, i.e. anything)."""
    try:
        params = inspect.signature(target).parameters.values()
    except (TypeError, ValueError):  # pragma: no cover - builtins without signatures
        return set()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return None
    return {p.name for p in params}


def _is_component(value: JsonValue) -> bool:
    return isinstance(value, dict) and "class" in value


def _resolve(value: JsonValue, context: Mapping[str, ContextValue]) -> object:
    """Build nested components; ``[name, component]`` pairs become tuples (pipeline steps, union members)."""
    if _is_component(value):
        return Component.model_validate(value).build(**context)
    if isinstance(value, list):
        if len(value) == 2 and isinstance(value[0], str) and _is_component(value[1]):
            return (value[0], _resolve(value[1], context))
        return [_resolve(v, context) for v in value]
    if isinstance(value, dict):
        return {k: _resolve(v, context) for k, v in value.items()}
    if isinstance(value, str) and value in NON_FINITE:
        return NON_FINITE[value]
    return value


def to_json_value(value: object) -> JsonValue:
    """Convert a parameter value (JSON scalars and containers, numpy scalars, estimators, CV splitters) to JSON."""
    if isinstance(value, Component):
        return value.model_dump(mode="json", exclude_defaults=True)
    if (hasattr(value, "get_params") or hasattr(value, "get_n_splits")) and not isinstance(value, type):
        return Component.from_object(value).model_dump(mode="json", exclude_defaults=True)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return non_finite_as_string(value)
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, list | tuple):
        return [to_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_json_value(v) for k, v in value.items()}
    raise TypeError(f"Cannot describe {value!r} as data; pass a JSON value, a Component or an estimator")


def _same(a: object, b: object) -> bool:
    """Whether a parameter holds its default (NaN counts as equal to NaN)."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    try:
        return bool(a == b) and type(a) is type(b)
    except (TypeError, ValueError):
        return False


class Component(BaseModel):
    """An importable callable plus its (JSON) parameters.

    Attributes:
        target: Import path of a class or factory function; written ``"class"`` in JSON.
        params: Keyword arguments. Nested ``{"class": ..., "params": ...}`` dicts are built recursively.
        name: Optional label used in reports (defaults to the target's class name).
    """

    model_config = ConfigDict(
        frozen=True, extra="forbid", validate_by_name=True, serialize_by_alias=True, ser_json_inf_nan="strings"
    )

    target: str = Field(alias="class")
    params: dict[str, JsonValue] = Field(default_factory=dict)
    name: str | None = None

    @field_validator("params")
    @classmethod
    def _finite_json(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        """Write non-finite floats as strings, so equal components compare and hash equal, before and after JSON."""
        return json_floats(value)

    @property
    def label(self) -> str:
        """``name`` if set, else the target's short name."""
        return self.name or self.target.replace(":", ".").rpartition(".")[2]

    @classmethod
    def of(cls, target: Target | str, /, **params: object) -> Self:
        """Describe ``target(**params)``; params may contain components, estimators or CV splitters.

        Use :meth:`named` to attach a label.

        Example:
            >>> from sklearn.ensemble import RandomForestClassifier
            >>> Component.of(RandomForestClassifier, n_estimators=10).target
            'sklearn.ensemble.RandomForestClassifier'
        """
        path = target if isinstance(target, str) else target_path(target)
        return cls(target=path, params={k: to_json_value(v) for k, v in params.items()})

    def named(self, name: str) -> Self:
        """A copy labelled ``name`` (used in reports)."""
        return self.model_copy(update={"name": name})

    @classmethod
    def from_object(cls, obj: object, name: str | None = None) -> Self:
        """Describe an existing scikit-learn style object by its constructor parameters (non-defaults only).

        Raises:
            TypeError: If the object has no ``get_params`` or a parameter is not representable as data.
        """
        signature = inspect.signature(type(obj)).parameters.values()
        defaults = {p.name: p.default for p in signature if p.default is not inspect.Parameter.empty}
        get_params = getattr(obj, "get_params", None)
        if get_params is not None:
            current: dict[str, object] = get_params(deep=False)
        else:  # e.g. CV splitters: constructor arguments stored as same-named attributes
            names = [p.name for p in signature if p.kind is not inspect.Parameter.VAR_KEYWORD]
            if not all(hasattr(obj, n) for n in names):
                raise TypeError(f"Cannot describe {type(obj).__name__}: use Component.of(...) instead")
            current = {n: getattr(obj, n) for n in names}
        params = {k: v for k, v in current.items() if not (k in defaults and _same(v, defaults[k]))}
        spec = cls.of(type(obj), **params)
        return spec.named(name) if name else spec

    def build(self, **context: ContextValue) -> object:
        """Instantiate the target (and nested components), injecting accepted context values.

        Args:
            **context: Values such as ``fs``, ``channel_names`` or ``random_state``; ``None`` values are ignored.

        Returns:
            The constructed object.
        """
        target = import_target(self.target)
        kwargs = {k: _resolve(v, context) for k, v in self.params.items()}
        accepted = _accepted(target)
        if accepted is not None:
            for key, value in context.items():
                if key in accepted and key not in kwargs and value is not None:
                    kwargs[key] = value
        return target(**kwargs)

    def build_as[T](self, kind: type[T], **context: ContextValue) -> T:
        """Like :meth:`build`, checking the result's type.

        Raises:
            TypeError: If the built object is not a ``kind``.
        """
        obj = self.build(**context)
        if not isinstance(obj, kind):
            raise TypeError(f"{self.target} built a {type(obj).__name__}, expected {kind.__name__}")
        return obj
