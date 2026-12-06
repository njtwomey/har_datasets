"""Subject-wise evaluation with complete, typed results.

* :mod:`~har_datasets.evaluation.splits`: protocols (LOSO, subject k-fold, predefined, holdout) and ``Folds``
* :mod:`~har_datasets.evaluation.metrics`: every metric, computed in one place (``compute_report``, ``score``)
* :mod:`~har_datasets.evaluation.report`: the typed results schema (``EvaluationReport``, saved as JSON)
* :mod:`~har_datasets.evaluation.runner`: ``fit_evaluate`` / ``fit_evaluate_transfer`` -> ``Evaluation``; ``fit`` ->
  ``Fitted`` (predict new windows)
* :mod:`~har_datasets.evaluation.fold_features`: ``fit_features``: learned representations, fitted once per fold
* :mod:`~har_datasets.evaluation.timeline`: segment metrics of predictions over time (edit score, segmental F1, ...)
* :mod:`~har_datasets.evaluation.compare`: ``compare``: statistical tests between methods, on one or many datasets
* :mod:`~har_datasets.evaluation.tasks`: ``fit_evaluate_tasks``: one evaluation per task (activity, room, ...)
"""

from har_datasets.evaluation.compare import Comparison, compare, nemenyi_cd, scores
from har_datasets.evaluation.fold_features import FoldFeatures, fit_features
from har_datasets.evaluation.metrics import compute_report, expected_calibration_error, score
from har_datasets.evaluation.report import (
    Averages,
    Calibration,
    ClassMetrics,
    Confusion,
    EvaluationReport,
    FoldReport,
    OverallMetrics,
    PredictedEvents,
    Provenance,
    Report,
    SegmentMetrics,
    Stats,
    TrueEvents,
)
from har_datasets.evaluation.runner import Evaluation, Fitted, fit, fit_evaluate, fit_evaluate_transfer
from har_datasets.evaluation.splits import Folds, get_splits, holdout, loso, predefined, subject_kfold
from har_datasets.evaluation.tasks import fit_evaluate_tasks
from har_datasets.evaluation.timeline import frame_segments, segment_metrics

__all__ = [
    "Averages",
    "Calibration",
    "ClassMetrics",
    "Comparison",
    "Confusion",
    "Evaluation",
    "EvaluationReport",
    "Fitted",
    "FoldFeatures",
    "FoldReport",
    "Folds",
    "OverallMetrics",
    "PredictedEvents",
    "Provenance",
    "Report",
    "SegmentMetrics",
    "Stats",
    "TrueEvents",
    "compare",
    "compute_report",
    "expected_calibration_error",
    "fit",
    "fit_evaluate",
    "fit_evaluate_tasks",
    "fit_evaluate_transfer",
    "fit_features",
    "frame_segments",
    "get_splits",
    "holdout",
    "loso",
    "nemenyi_cd",
    "predefined",
    "score",
    "scores",
    "segment_metrics",
    "subject_kfold",
]
