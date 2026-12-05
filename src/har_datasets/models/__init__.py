"""Models: bring any scikit-learn estimator; these are conveniences around that.

* any estimator accepting ``(n, channels, time)`` windows works with :func:`har_datasets.fit_evaluate`, e.g.
  ``make_pipeline(StatisticalFeatures(), YourClassifier())``
* :mod:`~har_datasets.models.baselines`: reference models as component specs, and ``build_model``
* :mod:`~har_datasets.models.tuning`: ``subject_search`` (grid / randomised search with subject-wise inner CV)
* :mod:`~har_datasets.models.deep`: Lightning models behind a scikit-learn adapter (``torch`` extra)
* :class:`~har_datasets.core.component.Component`: any estimator as data, for configs and benchmarks
"""

from har_datasets.core.component import Component
from har_datasets.models.baselines import BASELINES, build_model, feature_model
from har_datasets.models.tuning import subject_search

__all__ = ["BASELINES", "Component", "build_model", "feature_model", "subject_search"]
