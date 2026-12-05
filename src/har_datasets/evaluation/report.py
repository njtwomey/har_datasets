"""Typed evaluation records: every metric is computed once, stored, and can be looked up instead of recomputed.

Structure (all pydantic, so it round-trips through JSON)::

    EvaluationReport
    ├── classes, strategy, schema_version
    ├── folds: [FoldReport]            one per outer fold
    │   ├── fold, train_subjects, test_subjects, n_train, n_test, timings
    │   └── report: Report             metrics on that fold's test windows
    ├── pooled: Report                 metrics on all out-of-fold predictions together
    ├── across_folds: {metric: Stats}  mean / std / min / max / median / n of every overall metric over folds
    └── per_class_across_folds: {class: {metric: Stats}}

    Report
    ├── overall: OverallMetrics        accuracy, balanced accuracy, precision / recall / F1 / Jaccard /
    │                                  specificity (macro, micro, weighted), G-mean, kappa, MCC, and with
    │                                  probabilities: log loss, Brier, top-k accuracy, AUROC / average precision
    │                                  (macro, micro, weighted), ECE, MCE, confidence
    ├── per_class: {class: ClassMetrics}   support, tp / fp / fn / tn, precision, recall, specificity, F1,
    │                                      Jaccard, AUROC, average precision, Brier
    ├── confusion: Confusion           labels, counts, row- and column-normalised
    └── calibration: Calibration       reliability-diagram bins, ECE, MCE

Conventions: macro and weighted averages are over the classes present in the true labels (a test subject who
never performed an activity does not count as a zero). Undefined values (e.g. recall of an absent class, AUROC
with a single class) are ``None``, never NaN.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, JsonValue

SCHEMA_VERSION = 1
#: a JSON array with no nested arrays / objects (JSON strings cannot contain raw newlines, so this is safe)
_FLAT_ARRAY = re.compile(r"\[[^\[\]{}]*\]")


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Averages(_Model):
    """A per-class quantity averaged three ways."""

    macro: float | None
    micro: float | None
    weighted: float | None


_AVERAGED = frozenset({"auroc", "average_precision"})


class OverallMetrics(_Model):
    """Every scalar metric of one set of predictions. Probabilistic fields are None without probabilities."""

    n_samples: int
    n_classes_true: int
    n_classes_predicted: int
    accuracy: float
    error_rate: float
    balanced_accuracy: float | None
    balanced_accuracy_adjusted: float | None
    precision: Averages
    recall: Averages
    f1: Averages
    jaccard: Averages
    specificity: Averages
    g_mean: float | None
    cohen_kappa: float | None
    mcc: float | None
    log_loss: float | None = None
    brier: float | None = None
    top_2_accuracy: float | None = None
    top_3_accuracy: float | None = None
    auroc: Averages | None = None
    average_precision: Averages | None = None
    ece: float | None = None
    mce: float | None = None
    mean_confidence: float | None = None
    overconfidence: float | None = None

    def flat(self) -> dict[str, float | None]:
        """``{"accuracy": ..., "f1_macro": ..., "auroc_weighted": ...}``: nested averages joined with ``_``."""
        out: dict[str, float | None] = {}
        for name, value in self:
            if isinstance(value, Averages):
                out |= {f"{name}_{k}": v for k, v in value}
            elif name in _AVERAGED:  # None: keep the keys so every report flattens to the same columns
                out |= {f"{name}_{k}": None for k in ("macro", "micro", "weighted")}
            else:
                out[name] = None if value is None else float(value)
        return out


class ClassMetrics(_Model):
    """One-vs-rest metrics of a single class."""

    support: int
    predicted: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float | None
    recall: float | None
    specificity: float | None
    f1: float | None
    jaccard: float | None
    auroc: float | None = None
    average_precision: float | None = None
    brier: float | None = None


class Confusion(_Model):
    """Contingency table: rows are true classes, columns predicted classes."""

    labels: list[str]
    counts: list[list[int]]
    normalized_true: list[list[float | None]]
    normalized_pred: list[list[float | None]]

    def frame(self, normalize: str | None = None) -> pd.DataFrame:
        """As a labelled DataFrame (``normalize``: None for counts, ``"true"`` or ``"pred"``)."""
        data: list[list[int]] | list[list[float | None]] = (
            self.counts if normalize is None else self.normalized_true if normalize == "true" else self.normalized_pred
        )
        values = np.array([[np.nan if v is None else v for v in row] for row in data], dtype=float)
        return pd.DataFrame(
            values, index=pd.Index(self.labels, name="true"), columns=pd.Index(self.labels, name="pred")
        )


class CalibrationBin(_Model):
    """One equal-width bin of top-label confidence."""

    lower: float
    upper: float
    count: int
    confidence: float | None
    accuracy: float | None


class Calibration(_Model):
    """Reliability diagram of the top-label confidence."""

    n_bins: int
    ece: float
    mce: float
    bins: list[CalibrationBin]


class Report(_Model):
    """Everything measured on one set of predictions."""

    overall: OverallMetrics
    per_class: dict[str, ClassMetrics]
    confusion: Confusion
    calibration: Calibration | None = None

    def per_class_frame(self) -> pd.DataFrame:
        """Per-class metrics as a DataFrame (one row per class)."""
        return pd.DataFrame({c: m.model_dump() for c, m in self.per_class.items()}).T.rename_axis("class")


class Stats(_Model):
    """Distribution of a metric over folds (None-valued folds excluded; ``n`` counts the rest)."""

    mean: float | None
    std: float | None
    min: float | None
    max: float | None
    median: float | None
    n: int

    @classmethod
    def of(cls, values: list[float | None]) -> Stats:
        """Summarise values, ignoring None."""
        v = np.array([x for x in values if x is not None], dtype=float)
        if len(v) == 0:
            return cls(mean=None, std=None, min=None, max=None, median=None, n=0)
        std = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        return cls(
            mean=float(v.mean()), std=std, min=float(v.min()), max=float(v.max()), median=float(np.median(v)), n=len(v)
        )


class FoldReport(_Model):
    """One outer fold: who was trained / tested on, and everything measured on its test windows."""

    fold: int
    train_subjects: list[str]
    test_subjects: list[str]
    n_train: int
    n_test: int
    fit_seconds: float
    predict_seconds: float
    train_dataset: str | None = None
    test_dataset: str | None = None
    best_params: dict[str, JsonValue] | None = None
    best_inner_score: float | None = None
    #: cache key of the fitted model (``Cache(models=True)``), to reload it with ``cache.get_model(model_key)``
    model_key: str | None = None
    report: Report


class EvaluationReport(_Model):
    """The complete record of an evaluation."""

    schema_version: int = SCHEMA_VERSION
    strategy: str
    classes: list[str]
    folds: list[FoldReport]
    pooled: Report
    across_folds: dict[str, Stats]
    per_class_across_folds: dict[str, dict[str, Stats]]

    @classmethod
    def from_folds(cls, strategy: str, classes: list[str], folds: list[FoldReport], pooled: Report) -> EvaluationReport:
        """Assemble a report, computing the across-fold statistics."""
        flats = [f.report.overall.flat() for f in folds]
        across = {k: Stats.of([fl.get(k) for fl in flats]) for k in (flats[0] if flats else {})}
        numeric = [k for k, f in ClassMetrics.model_fields.items() if f.annotation is not int]
        per_class = {
            c: {
                k: Stats.of([getattr(f.report.per_class[c], k) for f in folds if c in f.report.per_class])
                for k in numeric
            }
            for c in classes
        }
        return cls(
            strategy=strategy, classes=classes, folds=folds, pooled=pooled, across_folds=across,
            per_class_across_folds=per_class,
        )  # fmt: skip

    def to_json(self) -> str:
        """Indented JSON with every innermost array (contingency-table rows, label lists) on a single line."""
        return _FLAT_ARRAY.sub(lambda m: re.sub(r"\s*\n\s*", " ", m.group(0)).replace("[ ", "[").replace(" ]", "]"),
                               self.model_dump_json(indent=2))  # fmt: skip

    def save(self, path: str | Path) -> Path:
        """Write :meth:`to_json` to ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: str | Path) -> EvaluationReport:
        """Read a report written by :meth:`save`."""
        return cls.model_validate_json(Path(path).read_text())
