"""Evaluate a model on every task of a set of windows: the activity, the room, ...

Each task is learnt on its own, by its own copy of the model, from the windows labelled for it (see
:meth:`Windows.task <har_datasets.core.windows.Windows.task>`); joint (multi-output) models that predict several
tasks at once are not covered.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from har_datasets.core.cache import Cache
from har_datasets.core.windows import Windows
from har_datasets.evaluation.inputs import FeatureSpec, select_rows
from har_datasets.evaluation.result import Classifier, Evaluation
from har_datasets.evaluation.runner import fit_evaluate
from har_datasets.evaluation.splits import Folds
from har_datasets.logging import logger
from har_datasets.models.tuning import ParamGrid


def fit_evaluate_tasks(
    windows: Windows,
    model: Classifier,
    *,
    tasks: Sequence[str] | None = None,
    features: FeatureSpec | None = None,
    strategy: str | Folds = "loso",
    grid_search: ParamGrid | None = None,
    inner_splits: int = 3,
    n_iter: int | None = None,
    scoring: str = "f1_macro",
    n_jobs: int | None = None,
    cache: Cache | None = None,
) -> dict[str, Evaluation]:
    """:func:`~har_datasets.evaluation.fit_evaluate` on every task of ``windows``: ``{task: Evaluation}``.

    Task ``t`` is evaluated on ``windows.task(t)`` (the windows labelled for it, with its classes). The folds are
    made once, from all of ``windows``, so fold ``i`` holds out the same subjects for every task and the results
    pair up by fold and subject.

    Example::

        results = hd.fit_evaluate_tasks(windows, RandomForestClassifier(), features="hand_crafted")
        {task: e.pooled()["f1_macro"] for task, e in results.items()}

    Args:
        windows: Windows of a dataset with several tasks (``windows.task_names``).
        model: Any scikit-learn compatible classifier; every task and fold fits its own clone.
        tasks: The tasks to evaluate, in order (default: every task, the target first).
        features: As in :func:`fit_evaluate`. Stateless features are computed (and cached) once per task; a
            precomputed matrix (one row per window of ``windows``) is cut to each task's windows. Learned
            ``FoldFeatures`` belong to one set of windows, so fit those per task and call :func:`fit_evaluate`.
        strategy: As in :func:`fit_evaluate`: a name or :class:`~har_datasets.evaluation.splits.Folds` (not explicit
            index splits, which would differ between tasks).
        grid_search: As in :func:`fit_evaluate`.
        inner_splits: As in :func:`fit_evaluate`.
        n_iter: As in :func:`fit_evaluate`.
        scoring: As in :func:`fit_evaluate`.
        n_jobs: As in :func:`fit_evaluate`.
        cache: As in :func:`fit_evaluate`.

    Returns:
        One evaluation per task; each records its task in ``report.provenance.task``.

    Raises:
        KeyError: If a task is not one of ``windows.task_names``.
        ValueError: If a precomputed matrix does not have one row per window.
    """
    names = list(windows.task_names if tasks is None else tasks)
    unknown = [t for t in names if t not in windows.task_names]
    if unknown:
        raise KeyError(f"No tasks {unknown}; available: {list(windows.task_names)}")
    if isinstance(features, np.ndarray) and len(features) != len(windows):
        raise ValueError(f"features has {len(features)} rows but there are {len(windows)} windows")
    folds = Folds.make(windows, strategy) if isinstance(strategy, str) else strategy
    out = {}
    for name in names:
        selected = windows.task(name)
        logger.info("Task {}: {}", name, selected)
        rows = np.flatnonzero(windows.task(name, labelled=False).y != "")  # the rows task() keeps
        task_features = select_rows(features, len(windows), rows)
        out[name] = fit_evaluate(
            selected, model, features=task_features, strategy=folds, grid_search=grid_search,
            inner_splits=inner_splits, n_iter=n_iter, scoring=scoring, n_jobs=n_jobs, cache=cache,
        )  # fmt: skip
    return out
