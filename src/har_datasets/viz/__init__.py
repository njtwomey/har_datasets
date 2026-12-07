"""Plots for datasets, windows, features and evaluation results (needs the ``viz`` extra: matplotlib).

Every function draws on a given ``ax`` (or a new figure) and returns it, so plots compose into your own
layouts. Colours follow one scheme (see :mod:`~har_datasets.viz.style`): a class keeps its colour across
plots, and identity never rests on colour alone.

* data: :func:`plot_session` (every channel over the activity timeline, in subplots by sensor, modality,
  placement or channel), :func:`plot_signals`, :func:`plot_labels`, :func:`plot_class_durations`
* windows: :func:`plot_window` (every time scale of multi-scale windows on one time axis)
* features: :func:`plot_feature_by_class`, :func:`plot_parallel` (the most separating features side by side, by
  class; chosen with :func:`separating_features`), :func:`plot_embedding`
* results: :func:`plot_confusion`, :func:`plot_reliability`, :func:`plot_per_class`, :func:`plot_folds`,
  :func:`plot_subjects` (every test subject, worst to best),
  :func:`plot_comparison`, :func:`plot_class_delta`, :func:`plot_timeline` (predictions over time)
* statistics (from :func:`har_datasets.compare`): :func:`plot_paired`, :func:`plot_differences`,
  :func:`plot_critical_difference`

Without ``ax``, every function opens a new pyplot figure. Notebooks show and close them for you; in a script,
close each figure once it is saved (``plt.close(ax.figure)``, or ``plt.close("all")``), or matplotlib keeps them
all in memory and warns once more than 20 are open.
"""

try:
    import matplotlib  # noqa: F401
except ImportError as exc:  # pragma: no cover - tested by hiding matplotlib
    raise ImportError(
        "har_datasets.viz needs matplotlib, which comes with the `viz` extra: "
        "pip install 'har-datasets[viz]', or uv sync --extra viz in a checkout"
    ) from exc

from har_datasets.viz.comparison import plot_critical_difference, plot_differences, plot_paired
from har_datasets.viz.evaluation import (
    plot_class_delta,
    plot_comparison,
    plot_confusion,
    plot_folds,
    plot_per_class,
    plot_reliability,
    plot_subjects,
)
from har_datasets.viz.features import (
    embed,
    plot_embedding,
    plot_feature_by_class,
    plot_parallel,
    separating_features,
)
from har_datasets.viz.signals import plot_class_durations, plot_labels, plot_session, plot_signals
from har_datasets.viz.style import class_styles, style_axes
from har_datasets.viz.timeline import plot_timeline
from har_datasets.viz.windows import plot_window

__all__ = [
    "class_styles",
    "embed",
    "plot_class_delta",
    "plot_class_durations",
    "plot_comparison",
    "plot_confusion",
    "plot_critical_difference",
    "plot_differences",
    "plot_embedding",
    "plot_feature_by_class",
    "plot_folds",
    "plot_labels",
    "plot_paired",
    "plot_parallel",
    "plot_per_class",
    "plot_reliability",
    "plot_session",
    "plot_signals",
    "plot_subjects",
    "plot_timeline",
    "plot_window",
    "separating_features",
    "style_axes",
]
