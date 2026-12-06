"""How subjects (``groups``) and time order (``sequences``) reach an estimator, however it is wrapped.

scikit-learn passes extra fit arguments only to estimators that ask for them by name, and a model is often wrapped:
in a :class:`~sklearn.pipeline.Pipeline` (per-fold features before it), in a hyper-parameter search, or in both. These
helpers look through those wrappers, so :func:`~har_datasets.fit_evaluate`, :func:`~har_datasets.fit`,
:class:`~har_datasets.models.TwoStageClassifier` and :func:`~har_datasets.models.subject_search` follow one set of
rules:

* ``groups`` (the subject of every window) goes to every estimator whose ``fit`` takes it, and to searches, whose
  inner cross-validation splits by it. Inside a pipeline it goes to the step that takes it, as ``<step>__groups``.
* ``sequences`` (recording and start time of every window, see
  :attr:`Windows.sequences <har_datasets.core.windows.Windows.sequences>`) goes to sequence models' ``fit``,
  ``predict`` and ``predict_proba``, also when the sequence model is the last step of a pipeline.
* Predictions (:func:`predictions`) are the model's own ``predict`` and, when it has one, its ``predict_proba``, in one
  pass where the model allows it: a pipeline's transforms run once for both, and a model with
  ``predict_with_proba`` (sequence models, :class:`~har_datasets.models.deep.TorchClassifier`) gives both at once.

Example:
    >>> from sklearn.linear_model import LogisticRegression
    >>> from sklearn.pipeline import make_pipeline
    >>> from sklearn.preprocessing import StandardScaler
    >>> from har_datasets.models import TwoStageClassifier
    >>> model = make_pipeline(StandardScaler(), TwoStageClassifier(LogisticRegression()))
    >>> sorted(fit_params(model, groups=[0, 1], sequences=[[0, 0.0], [1, 0.0]]))
    ['twostageclassifier__groups', 'twostageclassifier__sequences']
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.model_selection import (
    BaseCrossValidator,
    BaseShuffleSplit,
    GroupKFold,
    GroupShuffleSplit,
    LeaveOneGroupOut,
    LeavePGroupsOut,
    StratifiedGroupKFold,
)
from sklearn.model_selection._search import BaseSearchCV
from sklearn.pipeline import Pipeline

from har_datasets.core.types import FloatArray

#: cross-validation splitters that keep each subject (group) on one side of every split
GROUP_SPLITTERS = (GroupKFold, GroupShuffleSplit, LeaveOneGroupOut, LeavePGroupsOut, StratifiedGroupKFold)


def accepts(method: Callable[..., object] | None, name: str) -> bool:
    """Whether ``method`` takes a parameter called ``name``."""
    if method is None:
        return False
    try:
        return name in inspect.signature(method).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins without signatures
        return False


def _steps(pipeline: Pipeline) -> list[tuple[str, object]]:
    return [(name, step) for name, step in pipeline.steps if step is not None and step != "passthrough"]


def takes_groups(estimator: object) -> bool:
    """Whether ``estimator`` (a search, a pipeline step or the estimator itself) uses the subjects when fitting."""
    if isinstance(estimator, BaseSearchCV):
        return True
    if isinstance(estimator, Pipeline):
        return any(takes_groups(step) for _, step in _steps(estimator))
    return accepts(getattr(estimator, "fit", None), "groups")


def takes_sequences(estimator: object) -> bool:
    """Whether ``estimator`` is a sequence model: it, the last step of a pipeline, or the model a search tunes."""
    if isinstance(estimator, BaseSearchCV):
        return takes_sequences(estimator.estimator)
    if isinstance(estimator, Pipeline):
        steps = _steps(estimator)
        return bool(steps) and takes_sequences(steps[-1][1])
    return accepts(getattr(estimator, "fit", None), "sequences")


def fit_params(estimator: object, *, groups: object = None, sequences: object = None) -> dict[str, object]:
    """The keyword arguments that pass ``groups`` and ``sequences`` to ``estimator.fit`` wherever they are used.

    Args:
        estimator: An estimator, a pipeline or a search.
        groups: Subject of every training window, or None.
        sequences: :attr:`Windows.sequences <har_datasets.core.windows.Windows.sequences>` of the training windows,
            or None.

    Returns:
        ``{"groups": ...}``, ``{"<step>__sequences": ...}`` and so on; empty if nothing uses them.
    """
    if isinstance(estimator, Pipeline):
        steps = _steps(estimator)
        out: dict[str, object] = {}
        for i, (name, step) in enumerate(steps):
            last = i == len(steps) - 1
            inner = fit_params(step, groups=groups, sequences=sequences if last else None)
            out |= {f"{name}__{key}": value for key, value in inner.items()}
        return out
    if isinstance(estimator, BaseSearchCV):
        # a search's own ``groups`` feeds its splitter; the tuned estimator gets the rest (split along with X)
        inner = fit_params(estimator.estimator, groups=groups, sequences=sequences)
        out = {key: value for key, value in inner.items() if key != "groups"}
        return out | ({"groups": groups} if groups is not None else {})
    fit = getattr(estimator, "fit", None)
    out = {}
    if groups is not None and accepts(fit, "groups"):
        out["groups"] = groups
    if sequences is not None and accepts(fit, "sequences"):
        out["sequences"] = sequences
    return out


def predictor(estimator: object) -> object:
    """The estimator that predicts: a fitted search's best estimator, else ``estimator`` itself."""
    if isinstance(estimator, BaseSearchCV) and hasattr(estimator, "best_estimator_"):
        return estimator.best_estimator_
    return estimator


def predict_params(estimator: object, sequences: object = None) -> dict[str, object]:
    """The keyword arguments of ``predict`` / ``predict_proba`` (``sequences`` for sequence models)."""
    if sequences is None or not takes_sequences(estimator):
        return {}
    return {"sequences": sequences}


def routed_fit[E](estimator: E, X: ArrayLike, y: ArrayLike, *, groups: object = None, sequences: object = None) -> E:
    """Fit ``estimator``, passing ``groups`` and ``sequences`` wherever it uses them (see :func:`fit_params`).

    Returns:
        ``estimator``, fitted.
    """
    fit: Any = getattr(estimator, "fit")  # noqa: B009 - any estimator, typed loosely
    fit(X, y, **fit_params(estimator, groups=groups, sequences=sequences))
    return estimator


class Predictions(NamedTuple):
    """What a fitted model predicts for some windows."""

    #: the model's own ``predict``
    labels: np.ndarray
    #: its ``predict_proba`` (None without one), columns ordered as :attr:`classes`
    proba: FloatArray | None
    #: the predicting estimator's ``classes_`` (None if it has none)
    classes: np.ndarray | None


def _final(estimator: object, X: object) -> tuple[Any, object]:
    """The estimator that predicts, and its input: through fitted searches and pipelines (transformed once)."""
    est: Any = predictor(estimator)
    while isinstance(est, Pipeline):
        steps = _steps(est)
        for _, step in steps[:-1]:
            X = step.transform(X)  # type: ignore[attr-defined]
        est = predictor(steps[-1][1])
    return est, X


def predictions(estimator: object, X: ArrayLike, *, sequences: object = None) -> Predictions:
    """Labels from the fitted ``estimator``'s own ``predict`` and, if it has ``predict_proba``, its probabilities.

    One pass where the estimator allows it: a fitted search predicts with its best estimator, a pipeline's transforms
    run once for both, and an estimator with ``predict_with_proba(X)`` (sequence models, ``TorchClassifier``) gives
    both at once. The labels are always what ``predict`` gives (a decision threshold, a Viterbi path), never the
    argmax of the probabilities unless ``predict`` is that.

    Args:
        estimator: A fitted estimator, pipeline or search.
        X: Its input.
        sequences: :attr:`Windows.sequences <har_datasets.core.windows.Windows.sequences>` of the windows, for
            sequence models (ignored by others).

    Returns:
        The labels, the probabilities (or None) and their column order.
    """
    final, Xt = _final(estimator, X)
    kwargs = predict_params(final, sequences)
    both = getattr(final, "predict_with_proba", None)
    if both is not None:
        labels, proba = both(Xt, **kwargs)
    else:
        labels = final.predict(Xt, **kwargs)
        predict_proba = getattr(final, "predict_proba", None)
        proba = None if predict_proba is None else predict_proba(Xt, **kwargs)
    classes = getattr(final, "classes_", None)
    return Predictions(
        labels=np.asarray(labels),
        proba=None if proba is None else np.asarray(proba, dtype=np.float64),
        classes=None if classes is None else np.asarray(classes),
    )


def align_proba(proba: FloatArray, columns: Sequence[object], classes: Sequence[object]) -> FloatArray:
    """``proba`` (one column per entry of ``columns``) with its columns put in the order of ``classes``.

    Classes that are not among ``columns`` (a model never saw them) get probability 0.

    Raises:
        KeyError: If a column is not one of ``classes``.
    """
    index = {c: i for i, c in enumerate(classes)}
    out = np.zeros((len(proba), len(classes)))
    out[:, [index[c] for c in columns]] = proba
    return out


def _walk(estimator: object) -> Iterator[tuple[str, object]]:
    """``estimator`` and every estimator nested in it (as ``get_params(deep=True)`` names them)."""
    yield "", estimator
    if isinstance(estimator, BaseEstimator):
        for name, value in estimator.get_params(deep=True).items():
            if isinstance(value, BaseEstimator):
                yield name, value


def _mixes_subjects(cv: object) -> bool:
    """Whether a ``cv=`` value splits without regard to subjects."""
    if isinstance(cv, (*GROUP_SPLITTERS, str)):  # strings: "prefit" (no cross-validation)
        return False
    if cv is None or isinstance(cv, int | BaseCrossValidator | BaseShuffleSplit):
        return True
    return not hasattr(cv, "__iter__")  # explicit splits are the user's own: trust them


def subject_mixing(estimator: object) -> list[str]:
    """The cross-validating estimators in ``estimator`` whose inner folds ignore subjects, as ``"name (cv=...)"``.

    Searches, calibration and threshold tuning (anything with a ``cv`` parameter) validate on held-out folds of
    the training windows; unless the folds are split by subject, windows of one person (overlapping ones, even) end up
    on both sides, and the inner scores are optimistic.
    """
    found = []
    for name, est in _walk(estimator):
        params = est.get_params(deep=False) if isinstance(est, BaseEstimator) else {}
        if "cv" in params and _mixes_subjects(params["cv"]):
            found.append(f"{name or type(est).__name__} (cv={params['cv']!r})")
    return found


def warn_subject_mixing(estimator: object, stacklevel: int = 3) -> None:
    """Warn (``UserWarning``) about every cross-validating estimator in ``estimator`` whose folds mix subjects."""
    found = subject_mixing(estimator)
    if found:
        warnings.warn(
            f"{', '.join(found)}: this inner cross-validation ignores subjects, so its folds mix subjects and its "
            "scores are optimistic. Use har_datasets.models.subject_search, or a group-aware splitter such as "
            "GroupKFold (subjects reach it as groups).",
            UserWarning,
            stacklevel=stacklevel,
        )


def check_searchable(estimator: object, *, tuned: bool = False) -> None:
    """Raise if ``estimator`` is, or contains, a hyper-parameter search over a sequence model.

    A search scores its candidates with ``predict(X)``, without ``sequences=``, so every candidate of a sequence
    model would fail and the first one would win silently.

    Args:
        estimator: The model.
        tuned: The model itself is about to be tuned (``grid_search=``), so it must not be a sequence model either.

    Raises:
        ValueError: For a search over a sequence model.
    """
    searches = [(name, est.estimator) for name, est in _walk(estimator) if isinstance(est, BaseSearchCV)]
    for name, tuned_estimator in [*(([("", estimator)]) if tuned else []), *searches]:
        if takes_sequences(tuned_estimator):
            where = f" ({name})" if name else ""
            raise ValueError(
                f"Hyper-parameter search over a sequence model{where} is not supported yet: the search scores "
                "candidates with predict(X), without sequences=. Tune the stage-1 model instead "
                "(TwoStageClassifier(subject_search(base, grid))), or evaluate each setting with fit_evaluate."
            )
