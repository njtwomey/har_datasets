"""Run an estimator through an evaluation protocol and record everything (see :mod:`.report`).

:func:`fit` fits a model on all of a set of windows instead, to predict new ones (:class:`Fitted`).
"""

from __future__ import annotations

import inspect
import json
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Protocol, Self, cast

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from numpy.typing import ArrayLike, NDArray
from pydantic import JsonValue
from sklearn.base import TransformerMixin, clone
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    LeaveOneGroupOut,
    LeavePGroupsOut,
    StratifiedGroupKFold,
)
from sklearn.model_selection._search import BaseSearchCV
from sklearn.pipeline import Pipeline

from har_datasets.core.cache import Cache, derive
from har_datasets.core.component import Component, to_json_value
from har_datasets.core.dataset import ACTIVITY
from har_datasets.core.persistence import read_manifest
from har_datasets.core.types import FloatArray, Split
from har_datasets.core.windows import Windows
from har_datasets.evaluation.fold_features import FoldFeatures
from har_datasets.evaluation.metrics import compute_report
from har_datasets.evaluation.report import EvaluationReport, FoldReport, Provenance, Report
from har_datasets.evaluation.splits import Folds
from har_datasets.evaluation.timeline import frame_segments
from har_datasets.features.compute import ScaleSpecs, compute_features, is_stateless
from har_datasets.features.spec import PRESETS, FeatureSet
from har_datasets.logging import logger

PROBA_PREFIX = "proba__"


class Classifier(Protocol):
    """The scikit-learn classifier interface used by the runner."""

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the classifier."""
        ...

    def predict(self, X: ArrayLike) -> NDArray[np.str_]:
        """Predict labels."""
        ...


def _accepts(method: Callable[..., object] | None, name: str) -> bool:
    """Whether ``method`` takes a parameter called ``name``."""
    if method is None:
        return False
    try:
        return name in inspect.signature(method).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins without signatures
        return False


def _sequence_model(est: Classifier) -> bool:
    """Whether ``est`` (or the estimator a search tunes) takes ``sequences=``: the windows' order in time."""
    inner = est.estimator if isinstance(est, BaseSearchCV) else est
    return _accepts(getattr(inner, "fit", None), "sequences")


def _predict(
    est: Classifier, X: ArrayLike, classes: list[str], sequences: FloatArray | None = None
) -> tuple[NDArray[np.str_], FloatArray | None]:
    """Predict labels and, if supported, probabilities aligned to ``classes`` (missing classes get 0).

    Labels are the arg-max of the probabilities, except for sequence models (given ``sequences``), whose
    ``predict`` decodes whole sequences (e.g. the most likely sequence of activities) and is used as it is.
    """
    target = est.best_estimator_ if isinstance(est, BaseSearchCV) and hasattr(est, "best_estimator_") else est
    kwargs: dict[str, FloatArray] = {}
    if sequences is not None and _accepts(getattr(target, "predict", None), "sequences"):
        kwargs["sequences"] = sequences
    predict_proba = getattr(target, "predict_proba", None)
    if predict_proba is None:
        return np.asarray(target.predict(X, **kwargs)).astype(str), None
    raw = np.asarray(predict_proba(X, **kwargs), dtype=np.float64)
    est_classes = [str(c) for c in getattr(target, "classes_", [])]
    proba = np.zeros((raw.shape[0], len(classes)))
    for j, c in enumerate(est_classes):
        proba[:, classes.index(c)] = raw[:, j]
    if kwargs:
        return np.asarray(target.predict(X, **kwargs)).astype(str), proba
    return np.asarray(est_classes)[raw.argmax(axis=1)], proba


@dataclass(repr=False)
class Evaluation:
    """The outcome of :func:`fit_evaluate`: a complete typed report plus every out-of-fold prediction.

    Attributes:
        report: All metrics per fold, pooled and across folds (:class:`~.report.EvaluationReport`).
        predictions: One row per test window: ``fold, index, subject, session, start, y_true, y_pred`` and a
            ``proba__<class>`` column per class when the estimator has ``predict_proba``.
    """

    report: EvaluationReport
    predictions: pd.DataFrame

    def __repr__(self) -> str:
        r = self.report
        f1, acc = r.across_folds.get("f1_macro"), r.across_folds.get("accuracy")
        scores = (
            f", f1_macro={f1.mean:.3f}±{f1.std or 0:.3f}, accuracy={acc.mean:.3f}±{acc.std or 0:.3f}"
            if f1 is not None and acc is not None and f1.mean is not None and acc.mean is not None
            else ""
        )
        return f"Evaluation({r.strategy!r}, folds={len(r.folds)}, classes={len(r.classes)}{scores})"

    @property
    def classes(self) -> tuple[str, ...]:
        """Class order of the probability columns."""
        return tuple(self.report.classes)

    @property
    def probabilities(self) -> FloatArray | None:
        """Out-of-fold probabilities aligned with :attr:`predictions` rows (None without ``predict_proba``)."""
        cols = [f"{PROBA_PREFIX}{c}" for c in self.classes]
        if not all(c in self.predictions for c in cols):
            return None
        out: FloatArray = self.predictions[cols].to_numpy(dtype=np.float64)
        return out

    @property
    def folds(self) -> pd.DataFrame:
        """One row per fold: subjects, sizes, timings, tuned parameters and every overall metric."""
        rows = [
            {
                "fold": f.fold, "test_subjects": ",".join(f.test_subjects), "n_train": f.n_train, "n_test": f.n_test,
                "fit_seconds": f.fit_seconds, "predict_seconds": f.predict_seconds,
                "best_params": f.best_params, "best_inner_score": f.best_inner_score, **f.report.flat(),
            }
            for f in self.report.folds
        ]  # fmt: skip
        return pd.DataFrame(rows)

    def pooled(self) -> dict[str, float | None]:
        """Overall (and segment) metrics on all out-of-fold predictions together."""
        return self.report.pooled.flat()

    def summary(self) -> pd.DataFrame:
        """Every overall metric: mean / std / min / max / median over folds, and the pooled value."""
        df = pd.DataFrame({k: s.model_dump() for k, s in self.report.across_folds.items()}).T
        df["pooled"] = pd.Series(self.pooled())
        return df.astype(float).rename_axis("metric")  # None -> NaN, so the frame is numeric (rounds, plots)

    def confusion_matrix(self, normalize: str | None = "true") -> pd.DataFrame:
        """Pooled contingency table (``normalize``: ``"true"``, ``"pred"`` or None for counts)."""
        return self.report.pooled.confusion.frame(normalize)

    def per_class(self) -> pd.DataFrame:
        """Pooled per-class metrics."""
        return self.report.pooled.per_class_frame()

    @property
    def fold_subjects(self) -> Folds:
        """The folds this evaluation used, to evaluate something else on exactly the same ones."""
        return Folds.from_report(self.report)

    def model(self, fold: int, cache: Cache) -> Classifier:
        """The fitted model of fold ``fold``, reloaded from ``cache`` (evaluate with ``cache=Cache(models=True)``).

        Raises:
            KeyError: If that fold's model was not stored.
        """
        key = next((f.model_key for f in self.report.folds if f.fold == fold), None)
        model = cache.get_model(key) if key is not None else None
        if model is None:
            raise KeyError(f"No stored model for fold {fold}; evaluate with cache=Cache(models=True)")
        return cast("Classifier", model)

    def save(self, directory: str | Path) -> Path:
        """Write ``results.json`` (the report) and ``predictions.parquet`` into ``directory``."""
        directory = Path(directory)
        self.report.save(directory / "results.json")
        self.predictions.to_parquet(directory / "predictions.parquet")
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> Evaluation:
        """Read an evaluation written by :meth:`save`."""
        directory = Path(directory)
        return cls(
            report=EvaluationReport.load(directory / "results.json"),
            predictions=pd.read_parquet(directory / "predictions.parquet"),
        )


_GROUP_CV = (GroupKFold, GroupShuffleSplit, LeaveOneGroupOut, LeavePGroupsOut, StratifiedGroupKFold)


def _accepts_groups(estimator: Classifier) -> bool:
    """Whether ``estimator.fit`` takes ``groups`` (inner validation / hyper-parameter search by subject)."""
    if isinstance(estimator, BaseSearchCV):
        if not isinstance(estimator.cv, _GROUP_CV):
            logger.warning(
                "{} uses cv={!r}, which ignores subjects: inner folds will mix subjects. "
                "Use har_datasets.models.subject_search or a group-aware splitter.",
                type(estimator).__name__, estimator.cv,
            )  # fmt: skip
        return True
    return "groups" in inspect.signature(estimator.fit).parameters


def _search_outcome(est: Classifier) -> tuple[dict[str, JsonValue] | None, float | None]:
    if isinstance(est, BaseSearchCV) and hasattr(est, "best_params_"):
        params: dict[str, JsonValue] = {str(k): to_json_value(v) for k, v in est.best_params_.items()}
        return params, float(est.best_score_)
    return None, None


def _prediction_frame(
    windows: Windows, idx: np.ndarray, pred: NDArray[np.str_], proba: FloatArray | None, classes: list[str], fold: int
) -> pd.DataFrame:
    df = pd.DataFrame({
        "fold": fold, "index": idx, "subject": windows.subjects[idx], "session": windows.sessions[idx],
        "start": windows.start[idx], "y_true": windows.y[idx], "y_pred": pred,
    })  # fmt: skip
    if proba is not None:
        df = pd.concat([df, pd.DataFrame(proba, columns=[f"{PROBA_PREFIX}{c}" for c in classes])], axis=1)
    return df


def _model_key(data_key: str | None, estimator: Classifier, train_subjects: list[str]) -> str | None:
    """Cache key of ``estimator`` fitted on these subjects of the data ``data_key`` (None: not cacheable)."""
    if data_key is None:
        return None
    try:
        spec = Component.from_object(estimator).model_dump_json()
    except TypeError:
        logger.debug("{} is not describable as data: its fitted folds are not cached", type(estimator).__name__)
        return None
    payload = json.dumps({"model": spec, "train_subjects": train_subjects, "sklearn": sklearn.__version__})
    return derive(data_key, f"fit|{payload}")


def _fit_or_load(
    estimator: Classifier,
    windows: Windows,
    X: np.ndarray,
    train: np.ndarray,
    fold: int,
    cache: Cache | None,
    data_key: str | None,
) -> tuple[Classifier, float, str | None]:
    """The fitted estimator (from the model cache when an identical fit is stored), the fit time and its key."""
    train_subjects = sorted(np.unique(windows.subjects[train]).tolist())
    key = _model_key(data_key, estimator, train_subjects) if cache is not None and cache.models else None
    if key is not None and cache is not None and (stored := cache.get_model(key)) is not None:
        meta = read_manifest(cache.model_path(key)).get("meta")
        seconds = meta.get("fit_seconds") if isinstance(meta, dict) else None
        logger.info("fold {}: fitted model loaded from the cache", fold)
        return cast("Classifier", stored), float(seconds) if isinstance(seconds, int | float) else 0.0, key
    est = clone(estimator)
    t0 = time.perf_counter()
    _fit(est, X[train], windows, train)
    seconds = time.perf_counter() - t0
    if key is not None and cache is not None:
        cache.put_model(
            key, est, meta={"dataset": windows.dataset, "data_key": data_key, "fold": fold,
                            "train_subjects": list(train_subjects), "fit_seconds": seconds},
        )  # fmt: skip
    return est, seconds, key


def _fit(est: Classifier, X: np.ndarray, windows: Windows, rows: np.ndarray | slice) -> None:
    """Fit on ``windows[rows]``: with ``groups=`` (subjects) and ``sequences=`` (order in time) if ``est`` takes them.

    With subjects, inner validation and tuning are held out by subject, from the training subjects only.
    """
    kwargs: dict[str, np.ndarray] = {}
    if _accepts_groups(est):
        kwargs["groups"] = windows.subjects[rows]
    if _sequence_model(est):
        kwargs["sequences"] = windows.sequences[rows]
    est.fit(X, windows.y[rows], **kwargs)


def _with_segments(report: Report, frame: pd.DataFrame) -> Report:
    """``report`` plus the segment metrics of the predictions in ``frame``."""
    segments = frame_segments(frame)
    return report if segments is None else report.model_copy(update={"segments": segments})


def _run_fold(
    estimator: Classifier,
    windows: Windows,
    X: np.ndarray,
    fold: int,
    split: Split,
    classes: list[str],
    cache: Cache | None = None,
    data_key: str | None = None,
) -> tuple[FoldReport, pd.DataFrame]:
    train, test = split
    est, fit_seconds, key = _fit_or_load(estimator, windows, X, train, fold, cache, data_key)
    t1 = time.perf_counter()
    pred, proba = _predict(est, X[test], classes, windows.sequences[test] if _sequence_model(est) else None)
    t2 = time.perf_counter()
    frame = _prediction_frame(windows, test, pred, proba, classes, fold)
    report = _with_segments(compute_report(windows.y[test], pred, proba, classes), frame)
    best_params, best_score = _search_outcome(est)
    test_subjects = sorted(np.unique(windows.subjects[test]).tolist())
    o = report.overall
    logger.info(
        "fold {} (test={}): n_train={} n_test={} acc={:.3f} f1_macro={:.3f} fit={:.1f}s{}",
        fold, ",".join(test_subjects), len(train), len(test), o.accuracy, o.f1.macro or float("nan"), fit_seconds,
        f" best={best_params}" if best_params else "",
    )  # fmt: skip
    fold_report = FoldReport(
        fold=fold, train_subjects=sorted(np.unique(windows.subjects[train]).tolist()), test_subjects=test_subjects,
        n_train=len(train), n_test=len(test), fit_seconds=fit_seconds, predict_seconds=t2 - t1,
        best_params=best_params, best_inner_score=best_score, model_key=key, report=report,
    )  # fmt: skip
    return fold_report, frame


#: packages whose versions are recorded in every report (when installed)
_VERSIONED = ("har-datasets", "numpy", "scipy", "pandas", "scikit-learn", "torch", "lightning")


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in _VERSIONED:
        if name in {"torch", "lightning"} and name not in sys.modules:
            continue  # only when the evaluation could have used them
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
    return out


def _describe(obj: object) -> JsonValue:
    """A JSON description of a model or feature extractor: its component spec, else its class and repr."""
    try:
        return cast("JsonValue", Component.from_object(obj).model_dump(mode="json"))
    except TypeError:
        return {"class": f"{type(obj).__module__}.{type(obj).__qualname__}", "repr": repr(obj)[:2000]}


def _describe_features(features: FeatureSpec | FoldFeatures | None) -> JsonValue:  # noqa: PLR0911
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
        learned = {k: _describe(v) for k, v in some.items()} if isinstance(some, Mapping) else _describe(some)
        return {"learned": learned, "folds": features.folds.strategy, "key": features.key, "n": len(features.names)}
    if isinstance(features, Mapping):
        return {str(k): _describe_features(v) for k, v in features.items()}
    return _describe(features)


def _provenance(
    windows: Windows, features: FeatureSpec | FoldFeatures | None, estimator: Classifier, data_key: str | None
) -> Provenance:
    return Provenance(
        dataset=windows.dataset, n_windows=len(windows), windows=windows.fingerprint,
        recipe=cast("JsonValue", json.loads(windows.recipe)) if windows.recipe else None, task=windows.target,
        features=_describe_features(features), model=_describe(estimator), data_key=data_key, versions=_versions(),
        created=datetime.now(UTC).isoformat(timespec="seconds"),
    )  # fmt: skip


def _finish(
    strategy: str,
    classes: list[str],
    results: Sequence[tuple[FoldReport, pd.DataFrame]],
    provenance: Provenance | None = None,
) -> Evaluation:
    predictions = pd.concat([r[1] for r in results], ignore_index=True)
    cols = [f"{PROBA_PREFIX}{c}" for c in classes]
    proba = predictions[cols].to_numpy(dtype=np.float64) if all(c in predictions for c in cols) else None
    pooled = _with_segments(compute_report(predictions["y_true"], predictions["y_pred"], proba, classes), predictions)
    report = EvaluationReport.from_folds(strategy, classes, [r[0] for r in results], pooled, provenance)
    acc, f1 = report.across_folds["accuracy"], report.across_folds["f1_macro"]
    logger.info(
        "Done: f1_macro={:.3f}±{:.3f} acc={:.3f}±{:.3f} (pooled f1_macro={:.3f})",
        f1.mean or 0.0, f1.std or 0.0, acc.mean or 0.0, acc.std or 0.0, pooled.overall.f1.macro or 0.0,
    )  # fmt: skip
    return Evaluation(report=report, predictions=predictions)


type ParamGrid = Mapping[str, Sequence[object]] | Sequence[Mapping[str, Sequence[object]]]
#: what ``features=`` accepts: a preset name, a FeatureSet, a Component, a transformer, a precomputed matrix, or
#: (for multi-scale windows) a mapping from time scale to a preset name / FeatureSet / Component
type FeatureSpec = (
    str | FeatureSet | Component | TransformerMixin | np.ndarray | Mapping[str, str | FeatureSet | Component]
)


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


def _precompute(windows: Windows, features: FeatureSpec | None, cache: Cache | None) -> np.ndarray | None:
    """The feature matrix for all windows if ``features`` is stateless per window (or precomputed), else None."""
    if features is None:
        return None
    if isinstance(features, np.ndarray):
        if len(features) != len(windows):
            raise ValueError(f"features has {len(features)} rows but there are {len(windows)} windows")
        return features
    spec: ScaleSpecs | None
    if isinstance(features, str | FeatureSet | Component | Mapping):
        spec = features
    elif is_stateless(features):
        try:
            spec = Component.from_object(features)
        except TypeError:  # not describable as data: compute without caching
            return np.asarray(clone(features).fit_transform(windows.X), dtype=np.float64)
    else:
        return None
    try:
        F, _ = compute_features(windows, spec, cache)
    except ValueError:  # e.g. a Component building a fitted / stateful transformer
        return None
    return F


def _data_key(windows: Windows, features: FeatureSpec | None, F: np.ndarray | None) -> str | None:
    """Provenance of what the model is fitted on: the windows, or their features (None if unknown)."""
    fp = windows.fingerprint
    if fp is None or isinstance(features, np.ndarray):
        return None
    if F is None or features is None:  # the model (or a per-fold pipeline, part of its spec) sees windows.X
        return fp
    if isinstance(features, str | FeatureSet | Component):
        return derive(fp, PRESETS[features] if isinstance(features, str) else features)
    if isinstance(features, Mapping):
        specs = {k: (PRESETS[v] if isinstance(v, str) else v).model_dump_json() for k, v in sorted(features.items())}
        return derive(fp, json.dumps(specs))
    try:
        return derive(fp, Component.from_object(features))
    except TypeError:
        return None


def _assemble(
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
        estimator = Pipeline([("features", transformer), ("model", model)])

        def prefix(grid: Mapping[str, Sequence[object]]) -> dict[str, Sequence[object]]:
            return {k if k.startswith(("features__", "model__")) else f"model__{k}": v for k, v in grid.items()}

        if grid_search is not None:
            grid_search = prefix(grid_search) if isinstance(grid_search, Mapping) else [prefix(g) for g in grid_search]
    if grid_search is None:
        return estimator
    from har_datasets.models.tuning import subject_search

    search = subject_search(estimator, grid_search, n_splits=inner_splits, n_iter=n_iter, scoring=scoring)
    return cast("Classifier", search)


def fit_evaluate(
    windows: Windows,
    model: Classifier,
    *,
    features: FeatureSpec | FoldFeatures | None = None,
    strategy: str | Folds | list[Split] | None = None,
    grid_search: ParamGrid | None = None,
    inner_splits: int = 3,
    n_iter: int | None = None,
    scoring: str = "f1_macro",
    n_jobs: int | None = None,
    cache: Cache | None = None,
) -> Evaluation:
    """Fit ``model`` on every training fold (tuning it first if asked) and measure everything on the held-out subjects.

    Example::

        hd.fit_evaluate(
            windows,
            model=SGDClassifier(),
            features="hand_crafted",
            strategy="loso",
            grid_search={"alpha": [1e-4, 1e-3, 1e-2], "loss": ["hinge", "log_loss"]},
        )

    Validation is nested: a :data:`~har_datasets.core.types.Split` is only ``(train, test)``. Tuning and any
    internal validation (early stopping) use the training subjects only, split by subject.

    Args:
        windows: The data.
        model: Any scikit-learn compatible classifier (an instance; it is cloned per fold). Without ``features``
            it receives the raw ``(n, channels, time)`` windows.
        features: Inputs for ``model``: a feature preset name (``"hand_crafted"``), a
            :class:`~har_datasets.features.FeatureSet`, a :class:`~har_datasets.core.component.Component`, a
            transformer instance, or a precomputed ``(n_windows, n_features)`` matrix. Stateless extractors (all
            of :mod:`har_datasets.features`) are computed once for all windows and reused by every fold and grid
            candidate; anything else is fitted inside each training fold. Learned features fitted once per fold
            by :func:`~har_datasets.evaluation.fit_features` are used as they are, fold by fold, and only on the
            folds they were fitted for.
        strategy: Evaluation strategy (default: the folds of learned ``features``, else ``"loso"``), as a name
            (``"loso"``, ``"kfold-5"``, ``"predefined"``, ``"holdout"``, see
            :meth:`~har_datasets.evaluation.splits.Folds.make`), a :class:`~har_datasets.evaluation.splits.Folds`
            (fixed folds, e.g. shared by several experiments or taken from an earlier evaluation's
            ``fold_subjects``), or explicit ``(train_idx, test_idx)`` splits.
        grid_search: Parameter grid for ``model`` (its own parameter names, e.g. ``{"alpha": [...]}``; a list of
            grids is also accepted). Tuned within every outer training fold by subject-wise inner CV; the chosen
            parameters are recorded per fold. Use ``features__<param>`` to tune a per-fold feature transformer.
        inner_splits: Subject-wise inner folds for tuning.
        n_iter: Sample this many candidates (randomised search) instead of trying the whole grid.
        scoring: Inner selection metric (a scikit-learn scorer name).
        n_jobs: Outer folds run in parallel (joblib semantics).
        cache: Cache for computed features (keyed on the windows' flow fingerprint). With
            ``Cache(models=True)`` each fold's fitted model is stored too (keyed by data, features, model and
            training subjects): repeating an identical fit loads it instead, and :meth:`Evaluation.model` reloads it.

    Returns:
        The :class:`Evaluation`: a typed report of every metric, plus every out-of-fold prediction.
    """
    learned = features if isinstance(features, FoldFeatures) else None
    if learned is not None:
        learned.check(windows)
    F = None if learned is not None else _precompute(windows, features, cache)
    if features is None and windows.views:
        logger.warning("Without features= the model sees only the {} scale of multi-scale windows", windows.scale)
    if F is None and isinstance(features, Mapping):
        raise ValueError("A per-scale features mapping must contain stateless feature specs only")
    per_fold = (
        None if learned is not None or F is not None or features is None or isinstance(features, np.ndarray)
        else features
    )  # fmt: skip
    transformer = None if per_fold is None else _as_transformer(per_fold, windows)
    estimator = _assemble(model, transformer, grid_search, inner_splits, n_iter, scoring)
    if strategy is None:
        strategy = learned.folds if learned is not None else "loso"
    if isinstance(strategy, str | Folds):
        folds = Folds.make(windows, strategy) if isinstance(strategy, str) else strategy
        if learned is not None:
            learned.check(windows, folds)
        splits, name = folds.indexed_splits(windows), folds.strategy
    elif learned is not None:
        raise ValueError("Learned features need Folds (their own, by default), not explicit splits")
    else:
        splits, name = list(enumerate(strategy)), "custom"
    logger.info(
        "Evaluating {} on {} ({} folds{}{})", type(model).__name__, windows, len(splits),
        ", precomputed features" if F is not None else "", ", grid search" if grid_search is not None else "",
    )  # fmt: skip
    classes = sorted(set(windows.y.tolist()))
    X = windows.X if F is None else F
    data_key = learned.key if learned is not None else _data_key(windows, features, F)

    def inputs(fold: int) -> np.ndarray:
        return learned.matrix(fold, windows) if learned is not None else X

    results: list[tuple[FoldReport, pd.DataFrame]] = Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(estimator, windows, inputs(i), i, s, classes, cache, data_key) for i, s in splits
    )
    return _finish(name, classes, results, _provenance(windows, features, estimator, data_key))


@dataclass(repr=False)
class Fitted:
    """A model fitted on all of a set of windows, to predict others: another dataset, or new data without labels.

    Made by :func:`fit`. :meth:`predict` gives every window's predicted label and class probabilities;
    :meth:`evaluate` scores windows that have labels, with the same complete report as :func:`fit_evaluate` (one
    fold, trained on one set of windows and tested on the other).

    Attributes:
        estimator: The fitted estimator (a pipeline with the feature extractor, when ``features`` was given).
        classes: The classes it was trained on.
        channels: The channel names it expects, in order.
        length: Samples per window it expects.
        dataset: The dataset it was trained on.
        train_subjects: The subjects it was trained on.
        n_train: Number of training windows.
        fit_seconds: Time taken to fit.
        best_params: The tuned parameters (with ``grid_search``), else None.
        best_inner_score: Their subject-wise inner score, else None.
        task: The task it predicts (the training windows' ``target``); windows with several tasks are scored on it.
    """

    estimator: Classifier
    classes: tuple[str, ...]
    channels: tuple[str, ...]
    length: int
    dataset: str
    train_subjects: list[str]
    n_train: int
    fit_seconds: float
    best_params: dict[str, JsonValue] | None = None
    best_inner_score: float | None = None
    features: object = None
    task: str = ACTIVITY

    def __repr__(self) -> str:
        name = type(self.estimator).__name__
        task = "" if self.task == ACTIVITY else f", task={self.task!r}"
        return f"Fitted({name} on {self.dataset}: {self.n_train} windows, classes={len(self.classes)}{task})"

    def _check(self, windows: Windows) -> None:
        if tuple(windows.channel_names) != self.channels or windows.X.shape[2] != self.length:
            raise ValueError(
                f"Incompatible windows: the model expects channels {list(self.channels)} with {self.length} samples, "
                f"got {list(windows.channel_names)} with {windows.X.shape[2]}; harmonise the datasets first"
            )

    def _run(self, windows: Windows, classes: list[str]) -> tuple[pd.DataFrame, float]:
        self._check(windows)
        t0 = time.perf_counter()
        sequences = windows.sequences if _sequence_model(self.estimator) else None
        pred, proba = _predict(self.estimator, windows.X, classes, sequences)
        seconds = time.perf_counter() - t0
        return _prediction_frame(windows, np.arange(len(windows)), pred, proba, classes, 0), seconds

    def predict(self, windows: Windows) -> pd.DataFrame:
        """Every window's prediction: ``index, subject, session, start, y_true, y_pred`` and ``proba__<class>``.

        ``y_true`` is the window's label as given (``""`` for unlabelled windows), for the model's :attr:`task` when the
        windows have it; probabilities are there when the model has ``predict_proba``.

        Raises:
            ValueError: If the windows do not have the channels and length the model was trained on.
        """
        if self.task in windows.task_names:
            windows = windows.task(self.task, labelled=False)
        frame, _ = self._run(windows, list(self.classes))
        return frame.drop(columns="fold")

    def evaluate(self, windows: Windows) -> Evaluation:
        """Predict labelled windows and score them: an :class:`Evaluation` with one fold (strategy ``"transfer"``).

        Windows with several tasks are scored on the model's :attr:`task` (those labelled for it).

        Raises:
            ValueError: If the windows do not have the channels and length the model was trained on.
            KeyError: If the windows have no labels for the model's task.
        """
        windows = windows.task(self.task)
        classes = sorted(set(self.classes) | set(windows.y.tolist()))
        frame, seconds = self._run(windows, classes)
        proba_cols = [f"{PROBA_PREFIX}{c}" for c in classes]
        proba = frame[proba_cols].to_numpy(dtype=np.float64) if all(c in frame for c in proba_cols) else None
        fold = FoldReport(
            fold=0, train_subjects=self.train_subjects, test_subjects=sorted(set(windows.subjects.tolist())),
            n_train=self.n_train, n_test=len(windows), fit_seconds=self.fit_seconds, predict_seconds=seconds,
            train_dataset=self.dataset, test_dataset=windows.dataset, best_params=self.best_params,
            best_inner_score=self.best_inner_score,
            report=_with_segments(compute_report(windows.y, frame["y_pred"].to_numpy(), proba, classes), frame),
        )  # fmt: skip
        features = cast("FeatureSpec | None", self.features)
        return _finish("transfer", classes, [(fold, frame)], _provenance(windows, features, self.estimator, None))


def fit(
    windows: Windows,
    model: Classifier,
    *,
    features: str | FeatureSet | Component | TransformerMixin | None = None,
    grid_search: ParamGrid | None = None,
    inner_splits: int = 3,
    n_iter: int | None = None,
    scoring: str = "f1_macro",
) -> Fitted:
    """Fit a model on all of ``windows`` (their labelled ones), to predict other windows with.

    The counterpart of :func:`fit_evaluate` for deployment: no test subjects are held out, so the model learns
    from everyone. Predict new windows with ``fitted.predict(windows)`` (labels and class probabilities), or
    score another labelled dataset with ``fitted.evaluate(windows)``.

    Args:
        windows: Training windows.
        model: Any scikit-learn compatible classifier.
        features: As in :func:`fit_evaluate`: a preset name, a FeatureSet, a Component or a transformer (fitted
            here, on these windows).
        grid_search: As in :func:`fit_evaluate`: tuned by subject-wise cross-validation on these windows.
        inner_splits: Subject-wise folds for tuning.
        n_iter: Randomised search candidates (instead of the full grid).
        scoring: Inner selection metric.

    Returns:
        A :class:`Fitted` model.

    Example:
        >>> fitted = hd.fit(uci, model, features="hand_crafted")  # doctest: +SKIP
        >>> fitted.predict(new_windows)[["y_pred", "proba__walking"]]  # doctest: +SKIP
    """
    windows = windows.labelled()
    transformer = None if features is None else _as_transformer(features, windows)
    est = clone(_assemble(model, transformer, grid_search, inner_splits, n_iter, scoring))
    t0 = time.perf_counter()
    _fit(est, windows.X, windows, slice(None))
    seconds = time.perf_counter() - t0
    best_params, best_score = _search_outcome(est)
    return Fitted(
        estimator=est, classes=tuple(sorted(set(windows.y.tolist()))), channels=tuple(windows.channel_names),
        length=int(windows.X.shape[2]), dataset=windows.dataset, train_subjects=sorted(set(windows.subjects.tolist())),
        n_train=len(windows), fit_seconds=seconds, best_params=best_params, best_inner_score=best_score,
        features=features, task=windows.target,
    )  # fmt: skip


def fit_evaluate_transfer(
    train: Windows,
    test: Windows,
    model: Classifier,
    *,
    features: str | FeatureSet | Component | TransformerMixin | None = None,
    grid_search: ParamGrid | None = None,
    inner_splits: int = 3,
    n_iter: int | None = None,
    scoring: str = "f1_macro",
) -> Evaluation:
    """Train on one set of windows (e.g. dataset A) and test on another (dataset B).

    The same as ``fit(train, model, ...).evaluate(test)`` (see :func:`fit`).

    Args:
        train: Training windows.
        test: Test windows with the same channel layout and window length.
        model: Any scikit-learn compatible classifier.
        features: As in :func:`fit_evaluate` (fitted on ``train`` only).
        grid_search: As in :func:`fit_evaluate`; tuned on ``train`` by subject-wise CV.
        inner_splits: Subject-wise inner folds for tuning.
        n_iter: Randomised search candidates.
        scoring: Inner selection metric.

    Returns:
        A single-fold :class:`Evaluation`.

    Raises:
        ValueError: If the window shapes differ.
    """
    if train.X.shape[1:] != test.X.shape[1:]:
        raise ValueError(f"Incompatible shapes {train.X.shape} vs {test.X.shape}; harmonise the datasets first")
    logger.info("Transfer {} -> {}", train.dataset, test.dataset)
    fitted = fit(
        train, model, features=features, grid_search=grid_search, inner_splits=inner_splits, n_iter=n_iter,
        scoring=scoring,
    )  # fmt: skip
    return fitted.evaluate(test)
