"""Reference models, described as :class:`~har_datasets.core.component.Component` specs.

These are labelled examples, not a grammar: any scikit-learn compatible estimator can be evaluated directly,
and any importable estimator can be written as a component in a config. Copy and adapt freely::

    spec = BASELINES["rf_hand_crafted"]
    model = build_model(spec, fs=50)  # an sklearn Pipeline
    mine = Component.from_object(make_pipeline(StatisticalFeatures(), MyClassifier(alpha=3)))
"""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.base import BaseEstimator, clone

from har_datasets.core.component import Component

_PIPELINE = "sklearn.pipeline.Pipeline"


def _features(name: str) -> Component:
    return Component.of("har_datasets.features.make_features", name=name)


def feature_model(features: str | Component, classifier: Component, name: str | None = None) -> Component:
    """``Pipeline([("features", features), ("classifier", classifier)])`` as a component.

    Args:
        features: A feature preset name (see :data:`har_datasets.features.PRESETS`) or a component.
        classifier: The classifier component.
        name: Optional label.
    """
    feats = _features(features) if isinstance(features, str) else features
    spec = Component.of(_PIPELINE, steps=[["features", feats], ["classifier", classifier]])
    return spec.named(name) if name else spec


#: classifiers used by the baselines
RF = Component.of("sklearn.ensemble.RandomForestClassifier", n_estimators=300, min_samples_leaf=2, n_jobs=-1)
ET = Component.of("sklearn.ensemble.ExtraTreesClassifier", n_estimators=300, n_jobs=-1)
HGB = Component.of("sklearn.ensemble.HistGradientBoostingClassifier", max_iter=300)
LOGREG = Component.of(
    _PIPELINE,
    steps=[
        ["scale", Component.of("sklearn.preprocessing.StandardScaler")],
        ["logreg", Component.of("sklearn.linear_model.LogisticRegression", max_iter=3000)],
    ],
)


def _deep(arch: str) -> Component:
    return Component.of("har_datasets.models.deep.TorchClassifier", network=arch, epochs=30).named(arch)


#: label -> model spec
BASELINES: dict[str, Component] = {
    "rf_statistical": feature_model("statistical", RF, "rf_statistical"),
    "rf_hand_crafted": feature_model("hand_crafted", RF, "rf_hand_crafted"),
    "rf_comprehensive": feature_model("comprehensive", RF, "rf_comprehensive"),
    "et_hand_crafted": feature_model("hand_crafted", ET, "et_hand_crafted"),
    "hgb_hand_crafted": feature_model("hand_crafted", HGB, "hgb_hand_crafted"),
    "logreg_hand_crafted": feature_model("hand_crafted", LOGREG, "logreg_hand_crafted"),
    "logreg_ecdf": feature_model("ecdf", LOGREG, "logreg_ecdf"),
    "fcn": _deep("fcn"),
    "resnet": _deep("resnet"),
    "deepconvlstm": _deep("deepconvlstm"),
}


def build_model(
    model: str | Component | BaseEstimator,
    *,
    fs: float | None = None,
    channel_names: Sequence[str] | None = None,
    seed: int | None = 0,
) -> BaseEstimator:
    """Turn a baseline label, a component spec or an estimator into a fresh, unfitted estimator.

    Args:
        model: A key of :data:`BASELINES`, a :class:`Component`, or any estimator (cloned).
        fs: Sampling rate, injected into components that accept ``fs`` (feature extractors).
        channel_names: Injected into components that accept ``channel_names``.
        seed: Injected as ``random_state`` where accepted (None leaves defaults).

    Returns:
        An unfitted estimator.

    Raises:
        KeyError: For an unknown baseline label.
    """
    if isinstance(model, BaseEstimator):
        return clone(model)
    if isinstance(model, str):
        try:
            model = BASELINES[model]
        except KeyError:
            raise KeyError(f"Unknown model {model!r}; baselines: {sorted(BASELINES)}") from None
    names = list(channel_names) if channel_names is not None else None
    return model.build_as(BaseEstimator, fs=fs, channel_names=names, random_state=seed)
