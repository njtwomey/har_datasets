"""What a model is fitted on, from any form of ``features=``.

One resolver for :func:`~har_datasets.fit`, :func:`~har_datasets.fit_evaluate` and
:func:`~har_datasets.fit_evaluate_tasks`:

* Features that are stateless per window (every extractor of :mod:`har_datasets.features`) are computed once for
  all windows, cached, and shared by every fold and grid candidate.
* A features pipeline that starts with stateless steps and goes on with stateful ones (``make_pipeline(extractor,
  StandardScaler())``) has its stateless start computed once in the same way; only the rest is fitted per fold (and
  per grid candidate). Steps a grid tunes, and those after them, are fitted per fold.
* Anything else is fitted inside every training fold, as the first step of the model's pipeline.
* A precomputed matrix is used as it is, and learned :class:`~har_datasets.evaluation.FoldFeatures` fold by fold.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from sklearn.base import TransformerMixin, clone
from sklearn.pipeline import Pipeline

from har_datasets.core.cache import Cache
from har_datasets.core.component import Component
from har_datasets.core.fingerprint import derive
from har_datasets.core.windows import Windows
from har_datasets.evaluation.fold_features import FoldFeatures
from har_datasets.evaluation.result import Classifier
from har_datasets.features.compute import ScaleSpecs, compute_features, is_stateless, key_spec
from har_datasets.features.spec import PRESETS, FeatureSet
from har_datasets.logging import logger
from har_datasets.models.routing import check_searchable, warn_subject_mixing
from har_datasets.models.tuning import ParamGrid, subject_search

#: what ``features=`` accepts: a preset name, a FeatureSet, a Component, a transformer, a precomputed matrix, or
#: (for multi-scale windows) a mapping from time scale to a preset name / FeatureSet / Component
type FeatureSpec = (
    str | FeatureSet | Component | TransformerMixin | np.ndarray | Mapping[str, str | FeatureSet | Component]
)


@dataclass(frozen=True)
class ModelInputs:
    """What the model is fitted on, resolved from ``features=``."""

    #: the model's input for every window: the raw windows, or a feature matrix computed once
    X: np.ndarray
    #: what is fitted inside every training fold, as the first step of the model's pipeline (applied to ``X``)
    transformer: TransformerMixin | None = None
    #: learned features fitted per fold (:func:`~har_datasets.evaluation.fit_features`): fold k's matrix replaces X
    learned: FoldFeatures | None = None
    #: provenance of what the model is fitted on, the parent of every fold's model key (None: models not cached)
    data_key: str | None = None
    #: ``X`` is a feature matrix (computed here, or given), not the windows
    precomputed: bool = False


def feature_params(grid: ParamGrid | None) -> frozenset[str]:
    """The feature extractor's parameters that ``grid`` tunes: ``"features__<name>"`` keys, as ``<name>``."""
    if grid is None:
        return frozenset()
    grids = [grid] if isinstance(grid, Mapping) else list(grid)
    return frozenset(str(k).removeprefix("features__") for g in grids for k in g if str(k).startswith("features__"))


def select_rows[F](features: F, n_windows: int, rows: np.ndarray) -> F:
    """``features`` for ``rows`` of ``n_windows`` windows.

    A precomputed matrix with one row per window is cut to those rows; every other form is computed from the windows
    themselves, so it stays as it is (and so does a matrix of another length, which :func:`resolve` checks).
    """
    if isinstance(features, np.ndarray) and len(features) == n_windows:
        return cast("F", features[rows])
    return features


def _as_transformer(features: str | FeatureSet | Component | TransformerMixin, windows: Windows) -> TransformerMixin:
    if windows.views:
        logger.warning(
            "Per-fold features see only the {} scale of multi-scale windows (X); use stateless features "
            "(computed per scale) or windows.view(...) for the others",
            windows.scale,
        )
    names = list(windows.channel_names)
    if isinstance(features, str):
        features = PRESETS[features]
    if isinstance(features, FeatureSet):
        return features.build(windows.fs, names)
    if isinstance(features, Component):
        return features.build_as(TransformerMixin, fs=windows.fs, channel_names=names)
    return features


def _spec_key(fingerprint: str | None, spec: ScaleSpecs) -> str | None:
    """Provenance of the features ``spec`` computes from the windows ``fingerprint``.

    As in the feature cache, the extractors' execution parameters (such as EMD's ``n_jobs``) are left out: they
    change how the features are computed, never what, so models fitted on them are the same models.
    """
    if fingerprint is None:
        return None
    if isinstance(spec, Mapping):
        specs = {
            k: key_spec(PRESETS[v] if isinstance(v, str) else v).model_dump_json() for k, v in sorted(spec.items())
        }
        return derive(fingerprint, json.dumps(specs))
    return derive(fingerprint, key_spec(PRESETS[spec] if isinstance(spec, str) else spec))


def _precompute(
    windows: Windows, features: str | FeatureSet | Component | TransformerMixin, cache: Cache | None
) -> tuple[np.ndarray, str | None] | None:
    """The feature matrix of every window and its provenance, if ``features`` is stateless per window; else None."""
    spec: str | FeatureSet | Component
    if isinstance(features, str | FeatureSet | Component):
        spec = features
    elif is_stateless(features):
        try:
            spec = Component.from_object(features)
        except TypeError:  # not describable as data: compute without caching
            return np.asarray(clone(features).fit_transform(windows.X), dtype=np.float32), None
    else:
        return None
    try:
        F, _ = compute_features(windows, spec, cache)
    except ValueError:  # e.g. a Component building a fitted / stateful transformer
        return None
    return F, _spec_key(windows.fingerprint, spec)


def stateless_prefix(
    transformer: object, tuned: Collection[str] = ()
) -> tuple[TransformerMixin | None, TransformerMixin | None]:
    """A features pipeline split into its leading stateless steps (computed once) and the rest (fitted per fold).

    Args:
        transformer: The features.
        tuned: Its parameters a grid tunes (``"<step>__<param>"``): a tuned step, and every step after it, stays in
            the rest. A parameter of the pipeline itself keeps the whole pipeline per fold.

    Returns:
        ``(head, rest)``: ``(None, transformer)`` when nothing can be computed once (not a pipeline, or a
        pipeline starting with a stateful or tuned step). The head is the first step itself when it is the only one.
    """
    if not isinstance(transformer, Pipeline):
        return None, cast("TransformerMixin", transformer)
    names = [name for name, _ in transformer.steps]
    tuned_steps = {t.split("__", 1)[0] for t in tuned}
    if not tuned_steps <= set(names):
        return None, transformer
    k = 0
    for name, step in transformer.steps:
        if name in tuned_steps or not is_stateless(step):
            break
        k += 1
    if k == 0 or k == len(names):
        return None, transformer
    head, rest = clone(transformer), clone(transformer)
    head.steps, rest.steps = head.steps[:k], rest.steps[k:]
    return (head.steps[0][1] if k == 1 else head), rest


def resolve(  # noqa: PLR0911 - one return per form of features=
    windows: Windows,
    features: FeatureSpec | FoldFeatures | None,
    cache: Cache | None,
    *,
    tuned: Collection[str] = (),
    deployable: bool = False,
) -> ModelInputs:
    """What the model is fitted on, from any form of ``features=``.

    Args:
        windows: The (labelled) windows.
        features: As in :func:`~har_datasets.fit_evaluate`.
        cache: Feature cache.
        tuned: The feature parameters a grid tunes (see :func:`feature_params`): those features are fitted per fold.
        deployable: For :func:`~har_datasets.fit`: the features must be computable for new windows, so they become a
            transformer.

    Raises:
        TypeError: For forms :func:`~har_datasets.fit` cannot apply to new windows.
        ValueError: For a matrix of the wrong length, a per-scale mapping with stateful specs (or tuned), or learned
            features fitted on other windows.
    """
    if features is None:
        return ModelInputs(X=windows.X, data_key=windows.fingerprint)
    if deployable and isinstance(features, FoldFeatures | np.ndarray | Mapping):
        what = {FoldFeatures: "learned FoldFeatures (fitted per evaluation fold)", np.ndarray: "a precomputed matrix"}
        name = next((v for k, v in what.items() if isinstance(features, k)), "a per-scale mapping")
        raise TypeError(
            f"fit() cannot use {name}: the fitted model must compute its features for new windows. Pass a preset name, "
            "a FeatureSet, a Component or a transformer (fitted here on all the windows); for multi-scale windows, fit "
            "on windows.view(scale)."
        )
    if isinstance(features, FoldFeatures):
        features.check(windows)
        return ModelInputs(X=windows.X, learned=features, data_key=features.key)
    if isinstance(features, np.ndarray):
        if len(features) != len(windows):
            raise ValueError(f"features has {len(features)} rows but there are {len(windows)} windows")
        return ModelInputs(X=features, precomputed=True)
    if isinstance(features, Mapping):
        if tuned:
            raise ValueError("Per-scale features are computed once for all windows: grid_search cannot tune them")
        try:
            F, _ = compute_features(windows, features, cache)
        except ValueError as e:
            raise ValueError("A per-scale features mapping must contain stateless feature specs only") from e
        return ModelInputs(X=F, data_key=_spec_key(windows.fingerprint, features), precomputed=True)
    if deployable:
        return ModelInputs(X=windows.X, transformer=_as_transformer(features, windows), data_key=windows.fingerprint)
    if not tuned and (computed := _precompute(windows, features, cache)) is not None:
        return ModelInputs(X=computed[0], data_key=computed[1], precomputed=True)
    transformer = _as_transformer(features, windows)
    head, rest = stateless_prefix(transformer, tuned)
    if head is not None and rest is not None:
        source = windows.view(windows.scale) if windows.views else windows  # what the per-fold pipeline would see
        if (computed := _precompute(source, head, cache)) is not None:
            logger.info("Features: {} computed once, {} fitted per fold", type(head).__name__, type(rest).__name__)
            return ModelInputs(X=computed[0], transformer=rest, data_key=computed[1], precomputed=True)
    return ModelInputs(X=windows.X, transformer=transformer, data_key=windows.fingerprint)


def assemble(
    model: Classifier,
    transformer: TransformerMixin | None,
    grid_search: ParamGrid | None,
    inner_splits: int,
    n_iter: int | None,
    scoring: str,
) -> Classifier:
    """``model``, preceded by ``transformer`` if it must be fitted per fold, wrapped in a subject-wise search."""
    estimator: Classifier = model
    if transformer is not None:
        estimator = cast("Classifier", Pipeline([("features", transformer), ("model", model)]))

        def prefix(grid: Mapping[str, Sequence[object]]) -> dict[str, Sequence[object]]:
            return {k if k.startswith(("features__", "model__")) else f"model__{k}": v for k, v in grid.items()}

        if grid_search is not None:
            grid_search = prefix(grid_search) if isinstance(grid_search, Mapping) else [prefix(g) for g in grid_search]
    elif feature_params(grid_search):
        raise ValueError(
            "grid_search names features__ parameters, but there is no feature extractor to tune (features is None, "
            "a precomputed matrix or learned per fold)"
        )
    if grid_search is None:
        return estimator
    search = subject_search(estimator, grid_search, n_splits=inner_splits, n_iter=n_iter, scoring=scoring)
    return cast("Classifier", search)


def check_model(model: object, grid_search: ParamGrid | None, stacklevel: int = 4) -> None:
    """Refuse searches over sequence models; warn about inner cross-validation that mixes subjects."""
    check_searchable(model, tuned=grid_search is not None)
    warn_subject_mixing(model, stacklevel=stacklevel)
