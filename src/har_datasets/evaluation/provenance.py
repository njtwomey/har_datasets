"""Where an evaluation came from, as recorded in every report: data, features, model and software versions."""

from __future__ import annotations

import json
import platform
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, cast

import numpy as np
from pydantic import JsonValue

from har_datasets.core.component import Component
from har_datasets.core.windows import Windows
from har_datasets.evaluation.fold_features import FoldFeatures
from har_datasets.evaluation.report import Provenance
from har_datasets.features.spec import PRESETS, FeatureSet

if TYPE_CHECKING:
    from har_datasets.evaluation.inputs import FeatureSpec

#: packages whose versions are recorded in every report (when installed)
VERSIONED = ("har-datasets", "numpy", "scipy", "pandas", "scikit-learn", "torch", "lightning")


def versions() -> dict[str, str]:
    """Python's version and those of :data:`VERSIONED` (torch and lightning only once imported)."""
    out = {"python": platform.python_version()}
    for name in VERSIONED:
        if name in {"torch", "lightning"} and name not in sys.modules:
            continue  # only when the evaluation could have used them
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    return out


def describe(obj: object) -> JsonValue:
    """A JSON description of a model or feature extractor: its component spec, else its class and repr."""
    try:
        return cast("JsonValue", Component.from_object(obj).model_dump(mode="json"))
    except TypeError:
        return {"class": f"{type(obj).__module__}.{type(obj).__qualname__}", "repr": repr(obj)[:2000]}


def describe_features(features: FeatureSpec | FoldFeatures | None) -> JsonValue:  # noqa: PLR0911
    """A JSON description of any form of ``features=``."""
    if features is None:
        return None
    if isinstance(features, str):
        return {"preset": features, "spec": PRESETS[features].model_dump(mode="json")}
    if isinstance(features, FeatureSet | Component):
        return cast("JsonValue", features.model_dump(mode="json"))
    if isinstance(features, np.ndarray):
        return {"precomputed": list(features.shape)}
    if isinstance(features, FoldFeatures):
        some = next(iter(features.extractors.values()))
        learned = {k: describe(v) for k, v in some.items()} if isinstance(some, Mapping) else describe(some)
        return {"learned": learned, "folds": features.folds.strategy, "key": features.key, "n": len(features.names)}
    if isinstance(features, Mapping):
        return {str(k): describe_features(v) for k, v in features.items()}
    return describe(features)


def provenance(
    windows: Windows, features: FeatureSpec | FoldFeatures | None, estimator: object, data_key: str | None
) -> Provenance:
    """The provenance of evaluating ``estimator`` on ``windows`` with ``features``."""
    return Provenance(
        dataset=windows.dataset, n_windows=len(windows), windows=windows.fingerprint,
        recipe=cast("JsonValue", json.loads(windows.recipe)) if windows.recipe else None, task=windows.target,
        features=describe_features(features), model=describe(estimator), data_key=data_key, versions=versions(),
        created=datetime.now(UTC).isoformat(timespec="seconds"),
    )  # fmt: skip
