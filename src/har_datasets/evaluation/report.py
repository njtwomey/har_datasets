"""Typed evaluation records: every metric is computed once, stored, and can be looked up instead of recomputed.

Structure (all pydantic, so it round-trips through JSON)::

    EvaluationReport
    ├── classes, all_classes, strategy, schema_version
    ├── provenance: Provenance         dataset, windows (fingerprint and recipe), features, model, versions, time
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
    ├── calibration: Calibration       reliability-diagram bins, ECE, MCE
    └── segments: SegmentMetrics       the predictions over time: segments, edit score, segmental F1, switches
                                       per minute, Ward et al.'s event errors (see :mod:`.timeline`)

Conventions (schema version 3): macro and weighted averages of precision, recall, F1 and Jaccard follow
scikit-learn: they are over the classes in the true *or* predicted labels, and a class that is never predicted (or
never true) counts with 0 where its value is undefined. Classes in neither (a test subject who never performed an
activity, and was never predicted to) do not count. Balanced accuracy, G-mean, AUROC and average precision are over
the classes present in the true labels, as in scikit-learn. Undefined values (e.g. recall of an absent class, AUROC
with a single class) are ``None``, never NaN.

Older reports still load (:meth:`EvaluationReport.load`): their ``schema_version`` says which conventions their
numbers follow. Before version 3, macro and weighted averages were over the classes present in the true labels
only; version 1 has no provenance and no segment metrics. Reports written by a newer version of the library are
refused with a clear message rather than misread.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

SCHEMA_VERSION = 3


def compact_json(model: BaseModel, indent: int = 2) -> str:
    """``model`` as indented JSON, with every innermost array (one holding no arrays or objects) on a single line.

    Contingency-table rows and label lists then read as rows. The values are exactly those of
    ``model.model_dump_json()`` (non-finite floats are null), so the text loads back to an equal model.

    Example:
        >>> class Table(BaseModel):
        ...     rows: list[list[int]]
        >>> print(compact_json(Table(rows=[[1, 2], [3, 4]])))
        {
          "rows": [
            [1, 2],
            [3, 4]
          ]
        }
    """
    return _dump(json.loads(model.model_dump_json()), indent, 0)


def _dump(value: JsonValue, indent: int, level: int) -> str:
    pad, inner = " " * (indent * level), " " * (indent * (level + 1))
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [f"{inner}{json.dumps(k, ensure_ascii=False)}: {_dump(v, indent, level + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list):
        if all(not isinstance(v, dict | list) for v in value):
            return "[" + ", ".join(json.dumps(v, ensure_ascii=False) for v in value) + "]"
        return "[\n" + ",\n".join(inner + _dump(v, indent, level + 1) for v in value) + "\n" + pad + "]"
    return json.dumps(value, ensure_ascii=False)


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


class TrueEvents(_Model):
    """What became of each true event (a run of one class), after Ward et al. (2011).

    Every event falls in exactly one category: matched by one predicted event of its class (``correct``), split
    into several (``fragmented``), joined with neighbours of its class into one predicted event (``merged``),
    both, or not found at all (``deleted``).
    """

    n: int
    correct: int
    fragmented: int
    merged: int
    fragmented_merged: int
    deleted: int


class PredictedEvents(_Model):
    """What each predicted event (a run of one predicted class) is, after Ward et al. (2011).

    One of: matches one true event (``correct``), is one of several fragments of a true event (``fragmenting``),
    spans several true events (``merging``), both, or overlaps no true event of its class (``inserted``).
    """

    n: int
    correct: int
    fragmenting: int
    merging: int
    fragmenting_merging: int
    inserted: int


class SegmentMetrics(_Model):
    """The predictions as a sequence: segments (runs of one label) rather than windows (see :mod:`.timeline`)."""

    n_chains: int
    minutes: float | None
    true_segments: int
    predicted_segments: int
    #: predicted segments per true segment: 1 is ideal, flickering predictions raise it
    over_segmentation: float | None
    switches_per_minute_true: float | None
    switches_per_minute_predicted: float | None
    #: 1 - normalised edit distance between the true and predicted sequences of segment labels (Lea et al. 2016)
    edit_score: float | None
    #: segmental F1 at IoU thresholds 0.1, 0.25 and 0.5 (Lea et al. 2017)
    f1_at_10: float | None
    f1_at_25: float | None
    f1_at_50: float | None
    true_events: TrueEvents
    predicted_events: PredictedEvents

    def flat(self) -> dict[str, float | None]:
        """The headline numbers, named for tables: ``segment_edit``, ``segment_f1_50``, ``over_segmentation``, ..."""
        t, p = self.true_events, self.predicted_events
        return {
            "segment_edit": self.edit_score, "segment_f1_10": self.f1_at_10, "segment_f1_25": self.f1_at_25,
            "segment_f1_50": self.f1_at_50, "over_segmentation": self.over_segmentation,
            "switches_per_minute": self.switches_per_minute_predicted,
            "events_fragmented": (t.fragmented + t.fragmented_merged) / t.n if t.n else None,
            "events_merged": (t.merged + t.fragmented_merged) / t.n if t.n else None,
            "events_deleted": t.deleted / t.n if t.n else None,
            "events_inserted": p.inserted / p.n if p.n else None,
        }  # fmt: skip


class Report(_Model):
    """Everything measured on one set of predictions."""

    overall: OverallMetrics
    per_class: dict[str, ClassMetrics]
    confusion: Confusion
    calibration: Calibration | None = None
    segments: SegmentMetrics | None = None

    def flat(self) -> dict[str, float | None]:
        """Every scalar metric: :meth:`OverallMetrics.flat` and, when measured, :meth:`SegmentMetrics.flat`."""
        return self.overall.flat() | (self.segments.flat() if self.segments is not None else {})

    def per_class_frame(self) -> pd.DataFrame:
        """Per-class metrics as a DataFrame (one row per class)."""
        return pd.DataFrame({c: m.model_dump() for c, m in self.per_class.items()}).T.rename_axis("class")


class Stats(_Model):
    """Distribution of a metric over folds (None-valued folds excluded; ``n`` counts the rest).

    ``std`` is the sample standard deviation, None for a single fold (holdout, predefined and transfer runs).
    """

    mean: float | None
    std: float | None
    min: float | None
    max: float | None
    median: float | None
    n: int

    @classmethod
    def of(cls, values: list[float | None]) -> Stats:
        """Summarise values, ignoring None. The spread of fewer than two values (``std``) is None, not 0."""
        v = np.array([x for x in values if x is not None], dtype=float)
        if len(v) == 0:
            return cls(mean=None, std=None, min=None, max=None, median=None, n=0)
        std = float(v.std(ddof=1)) if len(v) > 1 else None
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


class Provenance(_Model):
    """Where a result came from: the data, how it was windowed, the features, the model and the software."""

    dataset: str
    n_windows: int
    #: fingerprint of the windows (see :mod:`har_datasets.core.cache`), None for ad-hoc windows
    windows: str | None = None
    #: the flow or pool that made the windows, with its source
    recipe: JsonValue = None
    #: the task evaluated (the windows' ``target``, see :meth:`Windows.task <har_datasets.core.windows.Windows.task>`)
    task: str = "activity"
    features: JsonValue = None
    model: JsonValue = None
    #: cache key of what the model was fitted on (windows or features), the parent of every fold's model key
    data_key: str | None = None
    versions: dict[str, str] = {}
    created: str | None = None


def _v1_to_v2(data: dict[str, Any]) -> dict[str, Any]:
    """Version 2 added provenance and segment metrics: version 1 reports have neither (both default to None)."""
    return data


def _v2_to_v3(data: dict[str, Any]) -> dict[str, Any]:
    """Version 3 changed the macro / weighted convention (numbers are kept as written) and added ``all_classes``."""
    return {**data, "all_classes": data.get("all_classes")}


#: version -> the migration from it to the next version (structure only: numbers keep the conventions they had)
_MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {1: _v1_to_v2, 2: _v2_to_v3}


class EvaluationReport(_Model):
    """The complete record of an evaluation.

    Attributes:
        schema_version: The schema the report was written with; it says which conventions its numbers follow (see
            the module docstring). Older reports are migrated on loading, newer ones refused.
        strategy: The evaluation strategy (``"loso"``, ``"kfold-5"``, ``"transfer"``, ...).
        classes: The classes in the evaluated windows, sorted: the order of confusion matrices and probabilities.
        all_classes: The windows' full class list in its own order (that of the dataset or task), including classes
            these windows lack: plots use it so a class keeps its colour across plots. None in reports before
            version 3.
    """

    schema_version: int = SCHEMA_VERSION
    strategy: str
    classes: list[str]
    all_classes: list[str] | None = None
    provenance: Provenance | None = None
    folds: list[FoldReport]
    pooled: Report
    across_folds: dict[str, Stats]
    per_class_across_folds: dict[str, dict[str, Stats]]

    @model_validator(mode="before")
    @classmethod
    def _migrate(cls, data: object) -> object:
        """Bring the stored structure of an older report up to date; refuse a report from a newer version."""
        if not isinstance(data, dict):
            return data
        version = data.get("schema_version", SCHEMA_VERSION)
        if not isinstance(version, int) or version < 1:
            raise ValueError(f"Invalid schema_version {version!r}")
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"This report has schema version {version}, written by a newer har-datasets; this version reads "
                f"schema versions up to {SCHEMA_VERSION}. Upgrade har-datasets to load it."
            )
        out = dict(data)
        for v in range(version, SCHEMA_VERSION):
            out = _MIGRATIONS[v](out)
        return out

    @classmethod
    def from_folds(
        cls,
        strategy: str,
        classes: list[str],
        folds: list[FoldReport],
        pooled: Report,
        provenance: Provenance | None = None,
        all_classes: list[str] | None = None,
    ) -> EvaluationReport:
        """Assemble a report, computing the across-fold statistics."""
        flats = [f.report.flat() for f in folds]
        keys = list(dict.fromkeys(k for fl in flats for k in fl))
        across = {k: Stats.of([fl.get(k) for fl in flats]) for k in keys}
        numeric = [k for k, f in ClassMetrics.model_fields.items() if f.annotation is not int]
        per_class = {
            c: {
                k: Stats.of([getattr(f.report.per_class[c], k) for f in folds if c in f.report.per_class])
                for k in numeric
            }
            for c in classes
        }
        return cls(
            strategy=strategy, classes=classes, all_classes=all_classes, provenance=provenance, folds=folds,
            pooled=pooled, across_folds=across, per_class_across_folds=per_class,
        )  # fmt: skip

    def to_json(self) -> str:
        """Indented JSON with every innermost array (contingency-table rows, label lists) on a single line."""
        return compact_json(self)

    def save(self, path: str | Path) -> Path:
        """Write :meth:`to_json` to ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: str | Path) -> EvaluationReport:
        """Read a report written by :meth:`save` (by this or an older version of the library).

        Raises:
            pydantic.ValidationError: If the file is not a report, or was written by a newer version (a
                ``ValueError`` whose message says so).
        """
        return cls.model_validate_json(Path(path).read_text())
