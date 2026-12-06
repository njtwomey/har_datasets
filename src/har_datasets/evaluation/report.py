"""Typed evaluation records: every metric is computed once, stored, and can be looked up instead of recomputed.

Structure (all pydantic, so it round-trips through JSON)::

    EvaluationReport
    ├── classes, strategy, schema_version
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

Conventions: macro and weighted averages are over the classes present in the true labels (a test subject who
never performed an activity does not count as a zero). Undefined values (e.g. recall of an absent class, AUROC
with a single class) are ``None``, never NaN. Reports of schema version 1 (no provenance, no segments) still load.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, JsonValue

SCHEMA_VERSION = 2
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


class EvaluationReport(_Model):
    """The complete record of an evaluation."""

    schema_version: int = SCHEMA_VERSION
    strategy: str
    classes: list[str]
    provenance: Provenance | None = None
    folds: list[FoldReport]
    pooled: Report
    across_folds: dict[str, Stats]
    per_class_across_folds: dict[str, dict[str, Stats]]

    @classmethod
    def from_folds(
        cls,
        strategy: str,
        classes: list[str],
        folds: list[FoldReport],
        pooled: Report,
        provenance: Provenance | None = None,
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
            strategy=strategy, classes=classes, provenance=provenance, folds=folds, pooled=pooled,
            across_folds=across, per_class_across_folds=per_class,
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
