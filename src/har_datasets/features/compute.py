"""Compute (and cache) feature matrices for whole sets of windows.

The extractors in this package are stateless per window (fitting only records shapes), so features can be
computed once for every window and reused across cross-validation folds and classifiers without leakage.
The cache key extends the windows' provenance chain with the feature spec's JSON.
"""

from __future__ import annotations

from sklearn.pipeline import FeatureUnion, Pipeline

from har_datasets.core.cache import Cache, derive
from har_datasets.core.component import Component
from har_datasets.core.types import FloatArray
from har_datasets.core.windows import Windows
from har_datasets.features.base import WindowFeatures
from har_datasets.features.spec import PRESETS, FeatureSet
from har_datasets.logging import logger, timed


def is_stateless(transformer: object) -> bool:
    """True for this package's extractors and unions / pipelines made only of them."""
    if isinstance(transformer, WindowFeatures):
        return True
    if isinstance(transformer, FeatureUnion):
        return all(is_stateless(t) for _, t in transformer.transformer_list if t not in ("drop", "passthrough"))
    if isinstance(transformer, Pipeline):
        return all(is_stateless(t) for _, t in transformer.steps)
    return False


def compute_features(
    windows: Windows, features: str | FeatureSet | Component, cache: Cache | None = None
) -> tuple[FloatArray, list[str]]:
    """Feature matrix for every window.

    Args:
        windows: The windows (fingerprinted windows from a :class:`~har_datasets.flows.Flow` are cacheable).
        features: A preset name, a :class:`FeatureSet`, or a component building a stateless transformer.
        cache: Optional cache.

    Returns:
        ``(F, names)`` with ``F`` of shape ``(n_windows, n_features)``.

    Raises:
        ValueError: If a component builds something that is not stateless per window.
    """
    spec = PRESETS[features] if isinstance(features, str) else features
    key = derive(windows.fingerprint, spec) if windows.fingerprint else None
    if cache is not None and key is not None:
        hit = cache.get_features(key)
        if hit is not None:
            logger.info("Features cached for {} ({} columns)", windows.dataset, hit[0].shape[1])
            return hit
    names_in = list(windows.channel_names)
    if isinstance(spec, FeatureSet):
        transformer: object = spec.build(windows.fs, names_in)
    else:
        transformer = spec.build(fs=windows.fs, channel_names=names_in)
    if not is_stateless(transformer) or not isinstance(transformer, WindowFeatures | FeatureUnion | Pipeline):
        raise ValueError(f"{type(transformer).__name__} is not a stateless per-window feature extractor")
    with timed(f"Computing features for {len(windows)} windows of {windows.dataset}"):
        F = transformer.fit_transform(windows.X).astype(float)
    names = [str(n) for n in transformer.get_feature_names_out()]
    if cache is not None and key is not None:
        cache.put_features(key, F, names)
    return F, names
