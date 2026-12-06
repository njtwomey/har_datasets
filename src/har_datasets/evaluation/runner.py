"""Run an estimator through an evaluation protocol and record everything (see :mod:`.report`).

:func:`fit_evaluate` learns from labelled windows only (windows kept unlabelled, label ``""``, are left out), reports
the model's own ``predict`` as its labels (``predict_proba`` feeds the probabilistic metrics only), and passes the
subjects (``groups``) and time order (``sequences``) to the model wherever it uses them, through pipelines and
searches (see :mod:`har_datasets.models.routing`). What the model is fitted on comes from :mod:`.inputs`; fitting on
all windows, to predict new ones, is :func:`~har_datasets.fit` (:mod:`.deploy`).

Folds run in parallel, each in its own process, unless the model parallelises itself (see :func:`default_jobs`).
Every process gets the fold's training and test rows and the model's inputs (shared through memory-mapped files,
not copied), so the result is the same as running the folds one after another.
"""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed
from numpy.typing import ArrayLike
from pydantic import JsonValue
from sklearn.base import BaseEstimator, clone

from har_datasets.core.cache import Cache
from har_datasets.core.types import Split
from har_datasets.core.windows import Windows
from har_datasets.evaluation.fold_features import FoldFeatures, FoldInput
from har_datasets.evaluation.inputs import FeatureSpec, assemble, check_model, feature_params, resolve, select_rows
from har_datasets.evaluation.model_cache import count_loads, fit_key, fit_or_load, model_store, spec_json
from har_datasets.evaluation.provenance import provenance
from har_datasets.evaluation.report import FoldReport
from har_datasets.evaluation.result import (
    Classifier,
    Evaluation,
    WindowTable,
    fold_report,
    from_folds,
    predict,
    search_outcome,
)
from har_datasets.evaluation.splits import Folds
from har_datasets.logging import logger
from har_datasets.models.routing import routed_fit, takes_sequences
from har_datasets.models.tuning import ParamGrid

#: evaluations of fewer windows run their folds one after another unless ``n_jobs`` says otherwise: starting worker
#: processes would take longer than the folds
PARALLEL_MIN_WINDOWS = 2_000
#: the model's input bytes a fold process holds at its peak, in multiples of the input (see :func:`default_jobs`)
_COPIES = 4
#: top-level packages whose models run in parallel themselves (threads, or a GPU the processes would share)
_SELF_PARALLEL = ("torch", "lightning", "pytorch_lightning", "skorch")


def _torch_model(obj: object) -> bool:
    module = type(obj).__module__
    return module.split(".")[0] in _SELF_PARALLEL or module.startswith("har_datasets.models.deep")


def parallel_inside(estimator: object) -> list[str]:
    """What in ``estimator`` runs in parallel itself: every ``n_jobs`` other than None or 1, and torch models.

    Example:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> parallel_inside(RandomForestClassifier(n_jobs=-1)), parallel_inside(RandomForestClassifier())
        (['n_jobs=-1'], [])
    """
    found = [type(estimator).__name__] if _torch_model(estimator) else []
    params = estimator.get_params(deep=True) if isinstance(estimator, BaseEstimator) else {}
    for name, value in params.items():
        if (name == "n_jobs" or name.endswith("__n_jobs")) and value not in (None, 1):
            found.append(f"{name}={value}")
        elif isinstance(value, BaseEstimator) and _torch_model(value):
            found.append(name)
    return found


def _physical_memory() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):  # pragma: no cover - platforms without sysconf
        return None


def default_jobs(estimator: object, n_folds: int, n_windows: int, nbytes: int) -> int:
    """How many folds :func:`fit_evaluate` runs at once when ``n_jobs`` is not given.

    One process per fold, up to the number of CPUs, except:

    * one at a time when the model parallelises itself (:func:`parallel_inside`: a forest with ``n_jobs=-1``, a
      torch model): processes on top of its own threads (or a shared GPU) would compete instead of adding speed;
    * one at a time for small evaluations (fewer than :data:`PARALLEL_MIN_WINDOWS` windows, or one fold);
    * at most as many processes as half the memory holds, counting four times the model's input per process: its
      training rows, a scaled or transformed copy, and the float64 copy most models make of float32 features (on
      realdisp, 30k windows of 4,401 features, seven processes ran slower than three, out of memory).

    Threaded maths libraries (BLAS, OpenMP) inside each process are limited to their share of the CPUs.

    Args:
        estimator: The model as fitted per fold.
        n_folds: Number of folds.
        n_windows: Number of windows.
        nbytes: Size of the model's input (features or windows) for all windows.
    """
    if n_folds < 2 or n_windows < PARALLEL_MIN_WINDOWS:
        return 1
    inside = parallel_inside(estimator)
    if inside:
        logger.info("Folds run one at a time: the model is parallel itself ({})", ", ".join(inside[:3]))
        return 1
    jobs = min(n_folds, int(cpu_count()))
    memory = _physical_memory()
    if memory is not None:
        jobs = min(jobs, max(1, memory // 2 // max(1, _COPIES * nbytes)))
    return jobs


@dataclass(frozen=True)
class _Outcome:
    report: FoldReport
    frame: pd.DataFrame
    #: the model was loaded from the cache (None: not cacheable)
    loaded: bool | None


def _run_fold(
    estimator: Classifier,
    inputs: np.ndarray | FoldInput,
    table: WindowTable,
    fold: int,
    split: Split,
    classes: list[str],
    store: Cache | None,
    data_key: str | None,
    spec: str | None,
    dataset: str,
) -> _Outcome:
    """Fit (or load) one fold's model, predict its test windows and measure everything; runs in a worker process."""
    train, test = (np.asarray(part, dtype=np.intp) for part in split)
    X = inputs.matrix() if isinstance(inputs, FoldInput) else inputs  # learned features: computed here, not kept
    train_subjects = sorted(np.unique(table.subjects[train]).tolist())
    key = fit_key(data_key, spec, train_subjects, train) if store is not None else None
    sequences = table.sequences

    def fit() -> Classifier:
        model: Classifier = clone(estimator)
        return routed_fit(
            model, X[train], table.y[train], groups=table.subjects[train],
            sequences=None if sequences is None else sequences[train],
        )  # fmt: skip

    meta: dict[str, JsonValue] = {
        "dataset": dataset, "data_key": data_key, "fold": fold, "train_subjects": list(train_subjects)
    }  # fmt: skip
    est, fit_seconds, loaded = fit_or_load(store, key, fit, what=f"fold {fold}: fitted model", meta=meta)
    t1 = time.perf_counter()
    pred, proba = predict(est, X[test], classes, None if sequences is None else sequences[test])
    predict_seconds = time.perf_counter() - t1
    frame = table.frame(test, pred, proba, classes, fold)
    best_params, best_score = search_outcome(est)
    report = FoldReport(
        fold=fold, train_subjects=train_subjects, test_subjects=sorted(np.unique(table.subjects[test]).tolist()),
        n_train=len(train), n_test=len(test), fit_seconds=fit_seconds, predict_seconds=predict_seconds,
        best_params=best_params, best_inner_score=best_score, model_key=key,
        report=fold_report(frame, classes, proba),
    )  # fmt: skip
    return _Outcome(report=report, frame=frame, loaded=None if key is None else loaded)


def _log_fold(fold: FoldReport) -> None:
    o = fold.report.overall
    logger.info(
        "fold {} (test={}): n_train={} n_test={} acc={:.3f} f1_macro={:.3f} fit={:.1f}s{}",
        fold.fold, ",".join(fold.test_subjects), fold.n_train, fold.n_test, o.accuracy, o.f1.macro or float("nan"),
        fold.fit_seconds, f" best={fold.best_params}" if fold.best_params else "",
    )  # fmt: skip


def _labelled(
    windows: Windows, features: FeatureSpec | FoldFeatures | None, strategy: str | Folds | list[Split] | None
) -> tuple[Windows, FeatureSpec | FoldFeatures | None, str | Folds | list[Split] | None, np.ndarray | None]:
    """The labelled windows, with a precomputed matrix and explicit splits to match, and the rows kept (None: all)."""
    keep = windows.y != ""
    if keep.all():
        return windows, features, strategy, None
    rows = np.flatnonzero(keep)
    logger.info("Leaving out {} unlabelled windows of {}", len(windows) - len(rows), len(windows))
    features = select_rows(features, len(windows), rows)
    if strategy is not None and not isinstance(strategy, str | Folds):
        position = np.full(len(windows), -1, dtype=np.intp)
        position[rows] = np.arange(len(rows))

        def remap(part: ArrayLike) -> np.ndarray:
            p = position[np.asarray(part, dtype=np.intp)]
            return p[p >= 0]

        strategy = [(remap(train), remap(test)) for train, test in strategy]
    return windows.labelled(), features, strategy, rows


def _warn_cache(cache: Cache | None, windows: Windows, data_key: str | None) -> None:
    if cache is None:
        return
    if windows.fingerprint is None:
        warnings.warn(
            "cache= is not used: these windows have no fingerprint, so neither their features nor fitted models can "
            "be cached. Windows made by a Flow have one: hd.Flow(window=hd.flows.Window(size=..., step=...))(ds).",
            UserWarning,
            stacklevel=3,
        )
    elif cache.models and data_key is None:
        warnings.warn(
            "Cache(models=True) stores no models here: the model's input has no provenance (a precomputed feature "
            "matrix, or a feature extractor that is not describable as a Component)",
            UserWarning,
            stacklevel=3,
        )


def _warn_untested(windows: Windows, folds: Folds) -> None:
    """Warn if folds that cross-validate (more than one) leave some subjects of ``windows`` untested."""
    untested = folds.untested(windows)
    if len(folds.test) > 1 and untested:
        warnings.warn(
            f"{len(untested)} subject(s) of these windows are in no fold's test set ({untested[:10]}): they are "
            "only ever trained on, and the pooled metrics leave them out",
            UserWarning,
            stacklevel=4,
        )


def _splits(
    windows: Windows, strategy: str | Folds | Sequence[Split], learned: FoldFeatures | None
) -> tuple[list[tuple[int, Split]], str]:
    """The numbered folds of ``strategy``, and its name."""
    if isinstance(strategy, str | Folds):
        folds = Folds.make(windows, strategy) if isinstance(strategy, str) else strategy
        if learned is not None:
            learned.check(windows, folds)
        splits = folds.indexed_splits(windows)
        _warn_untested(windows, folds)
        return splits, folds.strategy
    if learned is not None:
        raise ValueError("Learned features need Folds (their own, by default), not explicit splits")
    return list(enumerate(strategy)), "custom"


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
    internal validation (early stopping) use the training subjects only, split by subject: the subjects reach every
    estimator that uses them as ``groups``, inside pipelines and searches too (see
    :mod:`~har_datasets.models.routing`). A cross-validating estimator whose folds ignore subjects (e.g.
    ``GridSearchCV(cv=3)``) gets a warning.

    Unlabelled windows (label ``""``, kept with ``keep_unlabelled``) are left out: the model never learns or is
    scored on them. The reported labels are the model's own ``predict``; ``predict_proba``, when the model has it,
    feeds the probabilistic metrics only. A fold whose probabilities are not finite (NaN, from a diverged model)
    keeps its label metrics; its probabilistic ones, and the pooled ones, are left out with a warning.

    Args:
        windows: The data.
        model: Any scikit-learn compatible classifier (an instance; it is cloned per fold). Without ``features``
            it receives the raw ``(n, channels, time)`` windows.
        features: Inputs for ``model``: a feature preset name (``"hand_crafted"``), a
            :class:`~har_datasets.features.FeatureSet`, a :class:`~har_datasets.core.component.Component`, a
            transformer instance, or a precomputed ``(n_windows, n_features)`` matrix (one row per window given,
            labelled or not). Stateless extractors (all of :mod:`har_datasets.features`) are computed once for all
            windows and reused by every fold and grid candidate, and so is the stateless start of a features pipeline
            (``make_pipeline(extractor, StandardScaler())``: the extractor once, the scaler per fold); anything else,
            and anything ``grid_search`` tunes, is fitted inside each training fold (see :mod:`.inputs`). Learned
            features fitted once per fold by :func:`~har_datasets.evaluation.fit_features` are used as they are, fold
            by fold, and only on the folds they were fitted for.
        strategy: Evaluation strategy (default: the folds of learned ``features``, else ``"loso"``), as a name
            (``"loso"``, ``"kfold-5"``, ``"predefined"``, ``"holdout"``, see
            :meth:`~har_datasets.evaluation.splits.Folds.make`), a :class:`~har_datasets.evaluation.splits.Folds`
            (fixed folds, e.g. shared by several experiments or taken from an earlier evaluation's
            ``fold_subjects``), or explicit ``(train_idx, test_idx)`` splits (indices into ``windows``). Folds that
            leave some subjects untested (other than a single holdout fold) get a warning.
        grid_search: Parameter grid for ``model`` (its own parameter names, e.g. ``{"alpha": [...]}``; a list of
            grids is also accepted). Tuned within every outer training fold by subject-wise inner CV; the chosen
            parameters are recorded per fold. Use ``features__<param>`` to tune the feature extractor (then fitted per
            fold). Sequence models cannot be tuned yet (a clear error); tune their stage-1 model instead.
        inner_splits: Subject-wise inner folds for tuning.
        n_iter: Sample this many candidates (randomised search) instead of trying the whole grid.
        scoring: Inner selection metric (a scikit-learn scorer name).
        n_jobs: Folds evaluated at once, each in its own process (joblib semantics: 1 for one after another, -1 for
            every CPU). By default (None) one per fold up to the number of CPUs, but one at a time when the model
            parallelises itself (any ``n_jobs`` other than 1 inside it, such as a forest with ``n_jobs=-1``, or a
            torch model) and for small evaluations; see :func:`default_jobs`. Results do not depend on it.
        cache: Cache for computed features (keyed on the windows' flow fingerprint; windows without one get a
            warning, as nothing can be cached for them). With ``Cache(models=True)`` each fold's fitted model is
            stored too (keyed by data, features, model and training windows): repeating an identical fit loads it
            instead, and :meth:`Evaluation.model` reloads it.

    Returns:
        The :class:`Evaluation`: a typed report of every metric, plus every out-of-fold prediction.

    Raises:
        ValueError: For learned features on other windows or folds, a precomputed matrix of the wrong length, a
            search over a sequence model, or ``features__`` parameters without a feature extractor to tune.
    """
    check_model(model, grid_search)
    all_classes = list(windows.classes)
    windows, features, strategy, rows = _labelled(windows, features, strategy)
    inputs = resolve(windows, features, cache, tuned=feature_params(grid_search))
    if features is None and windows.views:
        logger.warning("Without features= the model sees only the {} scale of multi-scale windows", windows.scale)
    estimator = assemble(model, inputs.transformer, grid_search, inner_splits, n_iter, scoring)
    learned = inputs.learned
    if strategy is None:
        strategy = learned.folds if learned is not None else "loso"
    splits, name = _splits(windows, strategy, learned)
    _warn_cache(cache, windows, inputs.data_key)
    classes = sorted(set(windows.y.tolist()))
    table = WindowTable.of(windows, rows, sequences=takes_sequences(estimator))
    nbytes = inputs.X.nbytes + (len(windows) * len(learned.names) * 4 if learned is not None else 0)
    jobs = n_jobs if n_jobs is not None else default_jobs(estimator, len(splits), len(windows), nbytes)
    logger.info(
        "Evaluating {} on {} ({} folds{}{}{})", type(model).__name__, windows, len(splits),
        ", precomputed features" if inputs.precomputed else "", ", grid search" if grid_search else "",
        f", {jobs} at once" if jobs != 1 else "",
    )  # fmt: skip
    store = model_store(cache) if inputs.data_key is not None else None
    spec = spec_json(estimator) if store is not None else None

    def fold_inputs(fold: int) -> np.ndarray | FoldInput:
        return learned.fold_input(fold, windows) if learned is not None else inputs.X

    outcomes: list[_Outcome] = Parallel(n_jobs=jobs)(
        delayed(_run_fold)(
            estimator, fold_inputs(i), table, i, s, classes, store, inputs.data_key, spec, windows.dataset
        )
        for i, s in splits
    )
    count_loads(cache, [o.loaded for o in outcomes if o.loaded is not None])
    for o in outcomes:
        _log_fold(o.report)
    prov = provenance(windows, features, estimator, inputs.data_key)
    return from_folds(name, classes, [(o.report, o.frame) for o in outcomes], prov, all_classes)
