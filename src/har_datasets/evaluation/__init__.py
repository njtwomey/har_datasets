"""Subject-wise evaluation with complete, typed results.

* :mod:`~har_datasets.evaluation.splits`: protocols (LOSO, subject k-fold, predefined, holdout)
* :mod:`~har_datasets.evaluation.metrics`: every metric, computed in one place (``compute_report``, ``score``)
* :mod:`~har_datasets.evaluation.report`: the typed results schema (``EvaluationReport``, saved as JSON)
* :mod:`~har_datasets.evaluation.runner`: ``fit_evaluate`` / ``fit_evaluate_transfer`` -> ``Evaluation``
"""

from har_datasets.evaluation.metrics import compute_report, expected_calibration_error, score
from har_datasets.evaluation.report import (
    Averages,
    Calibration,
    ClassMetrics,
    Confusion,
    EvaluationReport,
    FoldReport,
    OverallMetrics,
    Report,
    Stats,
)
from har_datasets.evaluation.runner import Evaluation, fit_evaluate, fit_evaluate_transfer
from har_datasets.evaluation.splits import get_splits, holdout, loso, predefined, subject_kfold

__all__ = [
    "Averages",
    "Calibration",
    "ClassMetrics",
    "Confusion",
    "Evaluation",
    "EvaluationReport",
    "FoldReport",
    "OverallMetrics",
    "Report",
    "Stats",
    "compute_report",
    "expected_calibration_error",
    "fit_evaluate",
    "fit_evaluate_transfer",
    "get_splits",
    "holdout",
    "loso",
    "predefined",
    "score",
    "subject_kfold",
]
