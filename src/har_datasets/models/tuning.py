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
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV, GroupKFold, RandomizedSearchCV

from har_datasets.logging import logger

type ParamGrid = Mapping[str, Sequence[object]] | Sequence[Mapping[str, Sequence[object]]]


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
        n_splits: Inner folds (GroupKFold over subjects).
        n_iter: Number of sampled candidates; None for an exhaustive grid search.
        scoring: Selection metric (any scikit-learn scorer name).
        n_jobs: Parallel candidates.
        random_state: Seed for the randomised search and the shuffled group folds.

    Returns:
        The unfitted search; fit it with ``groups=subjects`` (``fit_evaluate`` does this).
    """
    cv = GroupKFold(n_splits=n_splits, shuffle=random_state is not None, random_state=random_state)
    if n_iter is None:
        search: GridSearchCV | RandomizedSearchCV = GridSearchCV(
            estimator, params, cv=cv, scoring=scoring, n_jobs=n_jobs, refit=True
        )
    else:
        search = RandomizedSearchCV(
            estimator, params, n_iter=n_iter, cv=cv, scoring=scoring, n_jobs=n_jobs, refit=True,
            random_state=random_state,
        )  # fmt: skip
    logger.debug("subject_search: {} with {}-fold subject-wise inner CV", type(search).__name__, n_splits)
    return search
