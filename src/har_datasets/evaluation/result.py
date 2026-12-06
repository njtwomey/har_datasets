"""The outcome of an evaluation, and how one is put together from the predictions of its folds.

An :class:`Evaluation` is a typed report plus every out-of-fold prediction.

The reported labels are always the model's own ``predict``; ``predict_proba``, when the model has it, feeds the
probabilistic metrics only (see :func:`~har_datasets.models.routing.predictions`).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from pydantic import JsonValue
from sklearn.model_selection._search import BaseSearchCV

from har_datasets.core.cache import Cache
from har_datasets.core.component import to_json_value
from har_datasets.core.types import FloatArray
from har_datasets.core.windows import Windows
from har_datasets.evaluation.metrics import compute_report
from har_datasets.evaluation.report import EvaluationReport, FoldReport, Provenance, Report
from har_datasets.evaluation.splits import Folds
from har_datasets.evaluation.timeline import frame_segments
from har_datasets.logging import logger
from har_datasets.models.routing import align_proba, predictions

#: prefix of the probability columns of prediction frames (``proba__<class>``)
PROBA_PREFIX = "proba__"


class Classifier(Protocol):
    """The scikit-learn classifier interface the evaluation uses."""

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Fit the classifier."""
        ...

    def predict(self, X: ArrayLike) -> NDArray[np.str_]:
        """Predict labels."""
        ...


def probability_matrix(frame: pd.DataFrame, classes: Sequence[str]) -> FloatArray | None:
    """The ``proba__<class>`` columns of a prediction frame as a matrix, in the order of ``classes`` (None without)."""
    cols = [f"{PROBA_PREFIX}{c}" for c in classes]
    if not all(c in frame for c in cols):
        return None
    out: FloatArray = frame[cols].to_numpy(dtype=np.float64)
    return out


def finite(proba: FloatArray | None) -> FloatArray | None:
    """``proba`` if every value is finite, else None (the probabilistic metrics are left out)."""
    return proba if proba is None or np.isfinite(proba).all() else None


def predict(
    est: object, X: ArrayLike, classes: list[str], sequences: FloatArray | None = None
) -> tuple[NDArray[np.str_], FloatArray | None]:
    """The model's own labels (``predict``) and, if it has ``predict_proba``, its probabilities aligned to ``classes``.

    Classes the model never saw get probability 0. Sequence models (given ``sequences``) decode whole chains of
    windows in both.
    """
    out = predictions(est, X, sequences=sequences)
    labels = out.labels.astype(str)
    if out.proba is None:
        return labels, None
    if out.classes is None:
        return labels, np.zeros((len(labels), len(classes)))
    return labels, align_proba(out.proba, [str(c) for c in out.classes], classes)


@dataclass(frozen=True)
class WindowTable:
    """What predictions are recorded against: each window's label, subject, recording and place in the caller's windows.

    A few small arrays, so that folds evaluated in other processes get them without the windows' signals.
    """

    y: np.ndarray
    subjects: np.ndarray
    sessions: np.ndarray
    start: np.ndarray
    #: the window's row in the caller's windows
    index: np.ndarray
    #: :attr:`Windows.sequences <har_datasets.core.windows.Windows.sequences>`, for sequence models (else None)
    sequences: FloatArray | None = None

    @classmethod
    def of(cls, windows: Windows, rows: np.ndarray | None = None, *, sequences: bool = False) -> WindowTable:
        """The table of ``windows``, whose rows are ``rows`` of the caller's windows (default: the same)."""
        return cls(
            y=windows.y, subjects=windows.subjects, sessions=windows.sessions, start=windows.start,
            index=np.arange(len(windows)) if rows is None else rows,
            sequences=windows.sequences if sequences else None,
        )  # fmt: skip

    def frame(
        self, idx: np.ndarray, pred: NDArray[np.str_], proba: FloatArray | None, classes: list[str], fold: int
    ) -> pd.DataFrame:
        """One row per predicted window ``idx``: ``fold, index, subject, session, start, y_true, y_pred, proba__*``."""
        df = pd.DataFrame({
            "fold": fold, "index": self.index[idx], "subject": self.subjects[idx], "session": self.sessions[idx],
            "start": self.start[idx], "y_true": self.y[idx], "y_pred": pred,
        })  # fmt: skip
        if proba is not None:
            df = pd.concat([df, pd.DataFrame(proba, columns=[f"{PROBA_PREFIX}{c}" for c in classes])], axis=1)
        return df


def search_outcome(est: object) -> tuple[dict[str, JsonValue] | None, float | None]:
    """The tuned parameters and their inner score, if ``est`` is a fitted search."""
    if isinstance(est, BaseSearchCV) and hasattr(est, "best_params_"):
        params: dict[str, JsonValue] = {str(k): to_json_value(v) for k, v in est.best_params_.items()}
        return params, float(est.best_score_)
    return None, None


def with_segments(report: Report, frame: pd.DataFrame) -> Report:
    """``report`` plus the segment metrics of the predictions in ``frame``."""
    segments = frame_segments(frame)
    return report if segments is None else report.model_copy(update={"segments": segments})


def fold_report(frame: pd.DataFrame, classes: list[str], proba: FloatArray | None = None) -> Report:
    """Every metric of one fold's predictions (``proba``: its probabilities, if already at hand)."""
    proba = probability_matrix(frame, classes) if proba is None else proba
    report = compute_report(frame["y_true"].to_numpy(), frame["y_pred"].to_numpy(), finite(proba), classes)
    return with_segments(report, frame)


def from_folds(
    strategy: str,
    classes: list[str],
    results: Sequence[tuple[FoldReport, pd.DataFrame]],
    provenance: Provenance | None = None,
    all_classes: list[str] | None = None,
) -> Evaluation:
    """The :class:`Evaluation` of some folds: their reports and predictions, pooled and summarised across folds."""
    for fold, frame in results:
        proba = probability_matrix(frame, classes)
        bad = 0 if proba is None else int((~np.isfinite(proba)).any(axis=1).sum())
        if bad:
            warnings.warn(
                f"Fold {fold.fold}: the model gave non-finite probabilities (NaN or infinity) for {bad} of "
                f"{len(frame)} test windows; that fold's probabilistic metrics (log loss, AUROC, calibration, ...) "
                "and the pooled ones are left out",
                UserWarning,
                stacklevel=3,
            )
    if len(results) == 1:  # one fold: its predictions are all of them
        predictions, pooled = results[0][1], results[0][0].report
    else:
        predictions = pd.concat([r[1] for r in results], ignore_index=True)
        pooled = fold_report(predictions, classes)
    report = EvaluationReport.from_folds(strategy, classes, [r[0] for r in results], pooled, provenance, all_classes)
    acc, f1 = report.across_folds["accuracy"], report.across_folds["f1_macro"]
    logger.info(
        "Done: f1_macro={:.3f}±{:.3f} acc={:.3f}±{:.3f} (pooled f1_macro={:.3f})",
        f1.mean or 0.0, f1.std or 0.0, acc.mean or 0.0, acc.std or 0.0, pooled.overall.f1.macro or 0.0,
    )  # fmt: skip
    return Evaluation(report=report, predictions=predictions)


@dataclass(repr=False)
class Evaluation:
    """The outcome of :func:`~har_datasets.fit_evaluate`: a complete typed report plus every out-of-fold prediction.

    Attributes:
        report: All metrics per fold, pooled and across folds (:class:`~.report.EvaluationReport`).
        predictions: One row per test window: ``fold, index, subject, session, start, y_true, y_pred`` and a
            ``proba__<class>`` column per class when the estimator has ``predict_proba``. ``index`` is the
            window's row in the windows given to :func:`~har_datasets.fit_evaluate`; ``y_pred`` is the model's own
            ``predict``.
    """

    report: EvaluationReport
    predictions: pd.DataFrame

    def __repr__(self) -> str:
        r = self.report
        parts = [repr(r.strategy), f"folds={len(r.folds)}", f"classes={len(r.classes)}"]
        for name in ("f1_macro", "accuracy"):
            s = r.across_folds.get(name)
            if s is not None and s.mean is not None:
                parts.append(f"{name}={s.mean:.3f}" + (f"±{s.std:.3f}" if s.std is not None else ""))
        return f"Evaluation({', '.join(parts)})"

    @property
    def classes(self) -> tuple[str, ...]:
        """Class order of the probability columns."""
        return tuple(self.report.classes)

    @property
    def probabilities(self) -> FloatArray | None:
        """Out-of-fold probabilities aligned with :attr:`predictions` rows (None without ``predict_proba``).

        A fold whose model gave non-finite probabilities keeps them as they were (NaN); its probabilistic metrics
        are left out of the report.
        """
        return probability_matrix(self.predictions, self.classes)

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
            KeyError: If there is no such fold, its model was not stored, or ``cache`` does not hold it.
        """
        folds = {f.fold: f for f in self.report.folds}
        if fold not in folds:
            raise KeyError(f"No fold {fold}; this evaluation has folds {sorted(folds)}")
        key = folds[fold].model_key
        if key is None:
            raise KeyError(
                f"Fold {fold}'s model was not stored: models are stored with cache=Cache(models=True), for windows "
                "with a fingerprint (made by a Flow), features that are not a precomputed matrix, and a model "
                "describable as a Component"
            )
        model = cache.get_model(key)
        if model is None:
            raise KeyError(f"Fold {fold}'s model ({key}) is not in {cache!r}: cleared, or stored in another cache")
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
