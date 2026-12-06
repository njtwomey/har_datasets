"""Hyper-parameter tuning with subject-wise inner cross-validation.

The usual entry point is ``hd.fit_evaluate(windows, model, features=..., grid_search={...})``, which builds the
search for you. :func:`subject_search` is the building block, for when you want the search object itself (it is
just another estimator, so it goes wherever a model goes; inner splits are grouped by subject and
``fit_evaluate`` passes the training subjects as ``groups``)::

    search = subject_search(
        make_pipeline(StatisticalFeatures(), RandomForestClassifier()),
        {"randomforestclassifier__max_depth": [None, 10, 20], "randomforestclassifier__n_estimators": [100, 300]},
    )
    result = hd.fit_evaluate(windows, search, strategy="loso")

Sequence models (:mod:`~har_datasets.models.sequence`) cannot be tuned this way yet: a search scores candidates with
``predict(X)``, without the windows' order in time. Tune their stage-1 model instead.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV, GroupKFold, RandomizedSearchCV

from har_datasets.logging import logger
from har_datasets.models.routing import check_searchable

type ParamGrid = Mapping[str, Sequence[object]] | Sequence[Mapping[str, Sequence[object]]]


class SubjectKFold(GroupKFold):  # type: ignore[misc]
    """``GroupKFold`` over subjects that makes fewer folds when there are fewer subjects than ``n_splits``.

    An outer training fold can hold fewer subjects than the inner folds asked for (``kfold-2`` on four subjects
    leaves two); the inner cross-validation then holds out one subject per fold instead of failing.

    Example:
        >>> cv = SubjectKFold(n_splits=3)
        >>> cv.get_n_splits(groups=["a", "a", "b", "b"])
        2
    """

    def get_n_splits(self, X: object = None, y: object = None, groups: ArrayLike | None = None) -> int:
        """The number of folds: ``n_splits``, or the number of subjects if that is smaller."""
        if groups is None:
            return int(self.n_splits)
        return min(int(self.n_splits), len(np.unique(np.asarray(groups))))

    def split(
        self, X: ArrayLike, y: ArrayLike | None = None, groups: ArrayLike | None = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """``(train, test)`` indices of every fold, with each subject on one side only.

        Raises:
            ValueError: Without ``groups``, or with fewer than two subjects.
        """
        if groups is None:
            raise ValueError("The 'groups' parameter should not be None: pass the subject of every window")
        n = self.get_n_splits(X, y, groups)
        if n < 2:
            raise ValueError(f"Subject-wise inner cross-validation needs at least two subjects, got {n}")
        if n < self.n_splits:
            logger.info("Inner cross-validation: {} folds instead of {} (only {} subjects)", n, self.n_splits, n)
        yield from GroupKFold(n_splits=n, shuffle=self.shuffle, random_state=self.random_state).split(X, y, groups)


def subject_search(
    estimator: BaseEstimator,
    params: ParamGrid,
    *,
    n_splits: int = 3,
    n_iter: int | None = None,
    scoring: str = "f1_macro",
    n_jobs: int | None = None,
    random_state: int | None = 0,
) -> GridSearchCV | RandomizedSearchCV:
    """A grid (or randomised, when ``n_iter`` is given) search whose inner CV is split by subject.

    Args:
        estimator: The estimator to tune.
        params: Parameter grid (or distributions for randomised search), in scikit-learn's ``step__param`` form.
        n_splits: Inner folds (:class:`SubjectKFold` over subjects; fewer when there are fewer subjects).
        n_iter: Number of sampled candidates; None for an exhaustive grid search.
        scoring: Selection metric (any scikit-learn scorer name).
        n_jobs: Parallel candidates.
        random_state: Seed for the randomised search and the shuffled group folds.

    Returns:
        The unfitted search; fit it with ``groups=subjects`` (``fit_evaluate`` does this).

    Raises:
        ValueError: If ``estimator`` is a sequence model (not supported yet, see the module docstring).
    """
    cv = SubjectKFold(n_splits=n_splits, shuffle=random_state is not None, random_state=random_state)
    if n_iter is None:
        search: GridSearchCV | RandomizedSearchCV = GridSearchCV(
            estimator, params, cv=cv, scoring=scoring, n_jobs=n_jobs, refit=True
        )
    else:
        search = RandomizedSearchCV(
            estimator, params, n_iter=n_iter, cv=cv, scoring=scoring, n_jobs=n_jobs, refit=True,
            random_state=random_state,
        )  # fmt: skip
    check_searchable(search)
    logger.debug("subject_search: {} with {}-fold subject-wise inner CV", type(search).__name__, n_splits)
    return search
