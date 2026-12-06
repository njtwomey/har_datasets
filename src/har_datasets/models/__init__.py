"""Models: bring any scikit-learn estimator; these are conveniences around that.

* any estimator accepting ``(n, channels, time)`` windows works with :func:`har_datasets.fit_evaluate`, e.g.
  ``make_pipeline(StatisticalFeatures(), YourClassifier())``
* :mod:`~har_datasets.models.baselines`: reference models as component specs, and ``build_model``
* :mod:`~har_datasets.models.tuning`: ``subject_search`` (grid / randomised search with subject-wise inner CV,
  ``SubjectKFold``)
* :mod:`~har_datasets.models.routing`: how subjects (``groups``) and time order (``sequences``) reach a model
  inside pipelines and searches
* :mod:`~har_datasets.models.sequence`: sequence models over windows in time order (``TwoStageClassifier``:
  a classifier, then a CRF on its probabilities; ``LinearChainCRF``)
* :mod:`~har_datasets.models.deep`: Lightning models behind a scikit-learn adapter (``torch`` extra)
* :class:`~har_datasets.core.component.Component`: any estimator as data, for configs and benchmarks
"""

from har_datasets.core.component import Component
from har_datasets.models.baselines import BASELINES, build_model, feature_model
from har_datasets.models.sequence import LinearChainCRF, TwoStageClassifier
from har_datasets.models.tuning import SubjectKFold, subject_search

__all__ = [
    "BASELINES",
    "Component",
    "LinearChainCRF",
    "SubjectKFold",
    "TwoStageClassifier",
    "build_model",
    "feature_model",
    "subject_search",
]
