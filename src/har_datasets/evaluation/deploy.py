"""Fit a model on all of a set of windows, to predict others: another dataset, or new data without labels.

:func:`fit` gives a :class:`Fitted` model; :func:`fit_evaluate_transfer` trains on one set of windows and scores
another (``fit(train, ...).evaluate(test)``). Features, tuning, subjects and time order are handled exactly as in
:func:`~har_datasets.fit_evaluate`.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from pydantic import JsonValue
from sklearn.base import TransformerMixin, clone

from har_datasets.core.component import Component
from har_datasets.core.dataset import ACTIVITY
from har_datasets.core.types import FloatArray
from har_datasets.core.windows import Windows
from har_datasets.evaluation.inputs import FeatureSpec, assemble, check_model, resolve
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
from har_datasets.features.spec import FeatureSet
from har_datasets.logging import logger
from har_datasets.models.routing import routed_fit, takes_sequences
from har_datasets.models.tuning import ParamGrid


def check_layout(channels: Sequence[str], length: int, windows: Windows, expects: str) -> None:
    """Raise unless ``windows`` have these channels (names and order) and samples per window.

    Raises:
        ValueError: If they differ.
    """
    if tuple(windows.channel_names) != tuple(channels) or windows.n_timesteps != length:
        raise ValueError(
            f"Incompatible windows: {expects} channels {list(channels)} with {length} samples, got "
            f"{list(windows.channel_names)} with {windows.n_timesteps}; harmonise the datasets first"
        )


@dataclass(repr=False)
class Fitted:
    """A model fitted on all of a set of windows, to predict others: another dataset, or new data without labels.

    Made by :func:`fit`. :meth:`predict` gives every window's predicted label and class probabilities;
    :meth:`evaluate` scores windows that have labels, with the same complete report as
    :func:`~har_datasets.fit_evaluate` (one fold, trained on one set of windows and tested on the other).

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

    def _run(self, windows: Windows, classes: list[str]) -> tuple[pd.DataFrame, FloatArray | None, float]:
        check_layout(self.channels, self.length, windows, "the model expects")
        t0 = time.perf_counter()
        sequences = windows.sequences if takes_sequences(self.estimator) else None
        pred, proba = predict(self.estimator, windows.X, classes, sequences)
        seconds = time.perf_counter() - t0
        frame = WindowTable.of(windows).frame(np.arange(len(windows)), pred, proba, classes, 0)
        return frame, proba, seconds

    def predict(self, windows: Windows) -> pd.DataFrame:
        """Every window's prediction: ``index, subject, session, start, y_true, y_pred`` and ``proba__<class>``.

        ``y_true`` is the window's label as given (``""`` for unlabelled windows), for the model's :attr:`task` when the
        windows have it; probabilities are there when the model has ``predict_proba``.

        Raises:
            ValueError: If the windows do not have the channels and length the model was trained on.
        """
        if self.task in windows.task_names:
            windows = windows.task(self.task, labelled=False)
        frame, _, _ = self._run(windows, list(self.classes))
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
        all_classes = list(dict.fromkeys([*windows.classes, *self.classes]))
        frame, proba, seconds = self._run(windows, classes)
        fold = FoldReport(
            fold=0, train_subjects=self.train_subjects, test_subjects=sorted(set(windows.subjects.tolist())),
            n_train=self.n_train, n_test=len(windows), fit_seconds=self.fit_seconds, predict_seconds=seconds,
            train_dataset=self.dataset, test_dataset=windows.dataset, best_params=self.best_params,
            best_inner_score=self.best_inner_score, report=fold_report(frame, classes, proba),
        )  # fmt: skip
        features = cast("FeatureSpec | None", self.features)
        prov = provenance(windows, features, self.estimator, None)
        return from_folds("transfer", classes, [(fold, frame)], prov, all_classes)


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

    The counterpart of :func:`~har_datasets.fit_evaluate` for deployment: no test subjects are held out, so the model
    learns from everyone. Predict new windows with ``fitted.predict(windows)`` (labels and class probabilities), or
    score another labelled dataset with ``fitted.evaluate(windows)``.

    Args:
        windows: Training windows.
        model: Any scikit-learn compatible classifier.
        features: As in :func:`~har_datasets.fit_evaluate`: a preset name, a FeatureSet, a Component or a
            transformer (fitted here, on these windows, and applied to every window the fitted model predicts). Forms
            that cannot be computed for new windows (a precomputed matrix, learned ``FoldFeatures``, a per-scale
            mapping) raise a ``TypeError`` saying so.
        grid_search: As in :func:`~har_datasets.fit_evaluate`: tuned by subject-wise cross-validation on these
            windows.
        inner_splits: Subject-wise folds for tuning.
        n_iter: Randomised search candidates (instead of the full grid).
        scoring: Inner selection metric.

    Returns:
        A :class:`Fitted` model.

    Raises:
        TypeError: For a ``features`` form that cannot be applied to new windows.
        ValueError: For a search over a sequence model.

    Example:
        >>> fitted = hd.fit(windows, model, features="hand_crafted")
        >>> fitted.predict(new_windows)[["y_pred", "proba__walking"]].shape
        (59, 2)
    """
    check_model(model, grid_search)
    windows = windows.labelled()
    inputs = resolve(windows, features, None, deployable=True)
    est = clone(assemble(model, inputs.transformer, grid_search, inner_splits, n_iter, scoring))
    sequences = windows.sequences if takes_sequences(est) else None
    t0 = time.perf_counter()
    routed_fit(est, windows.X, windows.y, groups=windows.subjects, sequences=sequences)
    seconds = time.perf_counter() - t0
    best_params, best_score = search_outcome(est)
    return Fitted(
        estimator=est, classes=tuple(sorted(set(windows.y.tolist()))), channels=tuple(windows.channel_names),
        length=windows.n_timesteps, dataset=windows.dataset, train_subjects=sorted(set(windows.subjects.tolist())),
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
        features: As in :func:`~har_datasets.fit_evaluate` (fitted on ``train`` only).
        grid_search: As in :func:`~har_datasets.fit_evaluate`; tuned on ``train`` by subject-wise CV.
        inner_splits: Subject-wise inner folds for tuning.
        n_iter: Randomised search candidates.
        scoring: Inner selection metric.

    Returns:
        A single-fold :class:`Evaluation`.

    Raises:
        ValueError: If the windows differ in channels (names and order) or length; checked before fitting.
    """
    check_layout(train.channel_names, train.n_timesteps, test, "the training windows have")
    logger.info("Transfer {} -> {}", train.dataset, test.dataset)
    fitted = fit(
        train, model, features=features, grid_search=grid_search, inner_splits=inner_splits, n_iter=n_iter,
        scoring=scoring,
    )  # fmt: skip
    return fitted.evaluate(test)
