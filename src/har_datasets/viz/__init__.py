"""Plots for datasets, windows, features and evaluation results (needs the ``viz`` extra: matplotlib).

Every function draws on a given ``ax`` (or a new figure) and returns it, so plots compose into your own
layouts. Colours follow one scheme (see :mod:`~har_datasets.viz.style`): a class keeps its colour across
plots, and identity never rests on colour alone.

* data: :func:`plot_session` (signals over the activity timeline), :func:`plot_signals`, :func:`plot_labels`,
  :func:`plot_class_durations`
* windows: :func:`plot_window` (every time scale of multi-scale windows on one time axis)
* features: :func:`plot_feature_by_class`, :func:`plot_embedding`
* results: :func:`plot_confusion`, :func:`plot_reliability`, :func:`plot_per_class`, :func:`plot_folds`,
  :func:`plot_comparison`, :func:`plot_class_delta`
"""

from har_datasets.viz.evaluation import (
    plot_class_delta,
    plot_comparison,
    plot_confusion,
    plot_folds,
    plot_per_class,
    plot_reliability,
)
from har_datasets.viz.features import embed, plot_embedding, plot_feature_by_class
from har_datasets.viz.signals import plot_class_durations, plot_labels, plot_session, plot_signals
from har_datasets.viz.style import class_styles, style_axes
from har_datasets.viz.windows import plot_window

__all__ = [
    "class_styles",
    "embed",
    "plot_class_delta",
    "plot_class_durations",
    "plot_comparison",
    "plot_confusion",
    "plot_embedding",
    "plot_feature_by_class",
    "plot_folds",
    "plot_labels",
    "plot_per_class",
    "plot_reliability",
    "plot_session",
    "plot_signals",
    "plot_window",
    "style_axes",
]
