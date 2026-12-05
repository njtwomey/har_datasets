"""Run an estimator through an evaluation protocol and record everything (see :mod:`.report`)."""

from __future__ import annotations

import inspect
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self, cast

import numpy as np
import pandas as pd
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

from har_datasets.core.cache import Cache
from har_datasets.core.component import Component, to_json_value
from har_datasets.core.types import FloatArray, Split
from har_datasets.core.windows import Windows
from har_datasets.evaluation.metrics import compute_report
from har_datasets.evaluation.report import EvaluationReport, FoldReport
from har_datasets.evaluation.splits import get_splits
from har_datasets.features.compute import compute_features, is_stateless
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


def _predict(est: Classifier, X: ArrayLike, classes: list[str]) -> tuple[NDArray[np.str_], FloatArray | None]:
    """Predict labels and, if supported, probabilities aligned to ``classes`` (missing classes get 0)."""
    predict_proba = getattr(est, "predict_proba", None)
    if predict_proba is None:
        return np.asarray(est.predict(X)).astype(str), None
    raw = np.asarray(predict_proba(X), dtype=np.float64)
    est_classes = [str(c) for c in getattr(est, "classes_", [])]
    proba = np.zeros((raw.shape[0], len(classes)))
    for j, c in enumerate(est_classes):
        proba[:, classes.index(c)] = raw[:, j]
    return np.asarray(est_classes)[raw.argmax(axis=1)], proba


@dataclass
class Evaluation:
    """The outcome of :func:`fit_evaluate`: a complete typed report plus every out-of-fold prediction.

    Attributes:
        report: All metrics per fold, pooled and across folds (:class:`~.report.EvaluationReport`).
        predictions: One row per test window: ``fold, index, subject, session, start, y_true, y_pred`` and a
            ``proba__<class>`` column per class when the estimator has ``predict_proba``.
    """

    report: EvaluationReport
    predictions: pd.DataFrame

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
                "best_params": f.best_params, **f.report.overall.flat(),
            }
            for f in self.report.folds
        ]  # fmt: skip
        return pd.DataFrame(rows)

    def pooled(self) -> dict[str, float | None]:
        """Overall metrics on all out-of-fold predictions together."""
        return self.report.pooled.overall.flat()

    def summary(self) -> pd.DataFrame:
        """Every overall metric: mean / std / min / max / median over folds, and the pooled value."""
        df = pd.DataFrame({k: s.model_dump() for k, s in self.report.across_folds.items()}).T
        df["pooled"] = pd.Series(self.pooled())
        return df.rename_axis("metric")

    def confusion_matrix(self, normalize: str | None = "true") -> pd.DataFrame:
        """Pooled contingency table (``normalize``: ``"true"``, ``"pred"`` or None for counts)."""
        return self.report.pooled.confusion.frame(normalize)

    def per_class(self) -> pd.DataFrame:
        """Pooled per-class metrics."""
        return self.report.pooled.per_class_frame()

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


def _run_fold(
    estimator: Classifier, windows: Windows, X: np.ndarray, fold: int, split: Split, classes: list[str]
) -> tuple[FoldReport, pd.DataFrame]:
    train, test = split
    est = clone(estimator)
    t0 = time.perf_counter()
    if _accepts_groups(est):
        # inner validation / tuning is then held out by subject, from the training subjects only
        est.fit(X[train], windows.y[train], groups=windows.subjects[train])
    else:
        est.fit(X[train], windows.y[train])
    t1 = time.perf_counter()
    pred, proba = _predict(est, X[test], classes)
    t2 = time.perf_counter()
    report = compute_report(windows.y[test], pred, proba, classes)
    best_params, best_score = _search_outcome(est)
    test_subjects = sorted(np.unique(windows.subjects[test]).tolist())
    o = report.overall
    logger.info(
        "fold {} (test={}): n_train={} n_test={} acc={:.3f} f1_macro={:.3f} fit={:.1f}s{}",
        fold, ",".join(test_subjects), len(train), len(test), o.accuracy, o.f1.macro or float("nan"), t1 - t0,
        f" best={best_params}" if best_params else "",
    )  # fmt: skip
    fold_report = FoldReport(
        fold=fold, train_subjects=sorted(np.unique(windows.subjects[train]).tolist()), test_subjects=test_subjects,
        n_train=len(train), n_test=len(test), fit_seconds=t1 - t0, predict_seconds=t2 - t1,
        best_params=best_params, best_inner_score=best_score, report=report,
    )  # fmt: skip
    return fold_report, _prediction_frame(windows, test, pred, proba, classes, fold)


def _finish(strategy: str, classes: list[str], results: Sequence[tuple[FoldReport, pd.DataFrame]]) -> Evaluation:
    predictions = pd.concat([r[1] for r in results], ignore_index=True)
    cols = [f"{PROBA_PREFIX}{c}" for c in classes]
    proba = predictions[cols].to_numpy(dtype=np.float64) if all(c in predictions for c in cols) else None
    pooled = compute_report(predictions["y_true"], predictions["y_pred"], proba, classes)
    report = EvaluationReport.from_folds(strategy, classes, [r[0] for r in results], pooled)
    acc, f1 = report.across_folds["accuracy"], report.across_folds["f1_macro"]
    logger.info(
        "Done: f1_macro={:.3f}±{:.3f} acc={:.3f}±{:.3f} (pooled f1_macro={:.3f})",
        f1.mean or 0.0, f1.std or 0.0, acc.mean or 0.0, acc.std or 0.0, pooled.overall.f1.macro or 0.0,
    )  # fmt: skip
    return Evaluation(report=report, predictions=predictions)


type ParamGrid = Mapping[str, Sequence[object]] | Sequence[Mapping[str, Sequence[object]]]
#: what ``features=`` accepts: a preset name, a FeatureSet, a Component, a transformer, or a precomputed matrix
type FeatureSpec = str | FeatureSet | Component | TransformerMixin | np.ndarray


def _as_transformer(features: str | FeatureSet | Component | TransformerMixin, windows: Windows) -> TransformerMixin:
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
    spec: str | FeatureSet | Component | None
    if isinstance(features, str | FeatureSet | Component):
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
    features: FeatureSpec | None = None,
    strategy: str | list[Split] = "loso",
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
            candidate; anything else is fitted inside each training fold.
        strategy: Evaluation strategy (``"loso"``, ``"kfold-5"``, ``"predefined"``, ``"holdout"``, see
            :func:`~har_datasets.evaluation.splits.get_splits`) or explicit splits.
        grid_search: Parameter grid for ``model`` (its own parameter names, e.g. ``{"alpha": [...]}``; a list of
            grids is also accepted). Tuned within every outer training fold by subject-wise inner CV; the chosen
            parameters are recorded per fold. Use ``features__<param>`` to tune a per-fold feature transformer.
        inner_splits: Subject-wise inner folds for tuning.
        n_iter: Sample this many candidates (randomised search) instead of trying the whole grid.
        scoring: Inner selection metric (a scikit-learn scorer name).
        n_jobs: Outer folds run in parallel (joblib semantics).
        cache: Cache for computed features (keyed on the windows' flow fingerprint).

    Returns:
        The :class:`Evaluation`: a typed report of every metric, plus every out-of-fold prediction.
    """
    F = _precompute(windows, features, cache)
    per_fold = None if F is not None or features is None or isinstance(features, np.ndarray) else features
    transformer = None if per_fold is None else _as_transformer(per_fold, windows)
    estimator = _assemble(model, transformer, grid_search, inner_splits, n_iter, scoring)
    splits = get_splits(windows, strategy) if isinstance(strategy, str) else strategy
    logger.info(
        "Evaluating {} on {} ({} folds{}{})", type(model).__name__, windows, len(splits),
        ", precomputed features" if F is not None else "", ", grid search" if grid_search is not None else "",
    )  # fmt: skip
    classes = sorted(set(windows.y.tolist()))
    X = windows.X if F is None else F
    results: list[tuple[FoldReport, pd.DataFrame]] = Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(estimator, windows, X, i, s, classes) for i, s in enumerate(splits)
    )
    return _finish(strategy if isinstance(strategy, str) else "custom", classes, results)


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
    classes = sorted(set(train.y.tolist()) | set(test.y.tolist()))
    transformer = None if features is None else _as_transformer(features, train)
    est = clone(_assemble(model, transformer, grid_search, inner_splits, n_iter, scoring))
    t0 = time.perf_counter()
    if _accepts_groups(est):
        est.fit(train.X, train.y, groups=train.subjects)
    else:
        est.fit(train.X, train.y)
    t1 = time.perf_counter()
    pred, proba = _predict(est, test.X, classes)
    t2 = time.perf_counter()
    best_params, best_score = _search_outcome(est)
    fold = FoldReport(
        fold=0, train_subjects=sorted(set(train.subjects.tolist())), test_subjects=sorted(set(test.subjects.tolist())),
        n_train=len(train), n_test=len(test), fit_seconds=t1 - t0, predict_seconds=t2 - t1,
        train_dataset=train.dataset, test_dataset=test.dataset, best_params=best_params, best_inner_score=best_score,
        report=compute_report(test.y, pred, proba, classes),
    )  # fmt: skip
    return _finish(
        "transfer", classes, [(fold, _prediction_frame(test, np.arange(len(test)), pred, proba, classes, 0))]
    )
