"""Compute (and cache) feature matrices for whole sets of windows.

The extractors in this package are stateless per window (fitting only records shapes), so features can be
computed once for every window and reused across cross-validation folds and classifiers without leakage.
The cache key extends the windows' provenance chain with the feature spec's JSON.

Multi-scale windows (from a :class:`~har_datasets.flows.Ticker`) get features per time scale, side by side,
with columns prefixed by the scale (``"20s/chest.acc.x__mean"``); each scale is cached on its own.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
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


type Spec = str | FeatureSet | Component
#: one spec for every time scale, or a spec per scale (scales left out get no features)
type ScaleSpecs = Spec | Mapping[str, Spec]


def compute_features(
    windows: Windows, features: ScaleSpecs, cache: Cache | None = None
) -> tuple[FloatArray, list[str]]:
    """Feature matrix for every window.

    Args:
        windows: The windows (fingerprinted windows from a :class:`~har_datasets.flows.Flow` are cacheable).
        features: A preset name, a :class:`FeatureSet`, or a component building a stateless transformer. For
            multi-scale windows, either one of those (applied to every scale) or a mapping from scale name to
            spec, e.g. ``{"1s": "hand_crafted", "20s": "statistical"}``.
        cache: Optional cache.

    Returns:
        ``(F, names)`` with ``F`` of shape ``(n_windows, n_features)``.

    Raises:
        ValueError: If a component builds something that is not stateless per window.
        KeyError: If a mapping names a scale the windows do not have.
    """
    if windows.views or isinstance(features, Mapping):
        return _per_scale(windows, features, cache)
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
        F, names = _transform_in_batches(transformer, windows.X)
    if cache is not None and key is not None:
        cache.put_features(key, F, names)
    return F, names


#: input bytes (as float64) per batch: bounds the extractors' temporaries and the union's per-batch outputs
BATCH_BYTES = 64 * 2**20


def _transform_in_batches(
    transformer: WindowFeatures | FeatureUnion | Pipeline, X: np.ndarray
) -> tuple[FloatArray, list[str]]:
    """Fit on one window (stateless extractors only record shapes), then fill a preallocated matrix batch by batch.

    A ``FeatureUnion`` keeps every member's output alive while it concatenates them, so transforming all windows at
    once needs twice the final matrix; batches keep that overhead to one batch.
    """
    transformer.fit(X[:1])
    names = [str(n) for n in transformer.get_feature_names_out()]
    F = np.empty((len(X), len(names)), dtype=np.float64)
    per_window = max(1, int(np.prod(X.shape[1:])) * 8)
    step = max(1, BATCH_BYTES // per_window)
    for a in range(0, len(X), step):
        F[a : a + step] = transformer.transform(X[a : a + step])
    return F, names


def _per_scale(windows: Windows, features: ScaleSpecs, cache: Cache | None) -> tuple[FloatArray, list[str]]:
    specs = dict(features) if isinstance(features, Mapping) else dict.fromkeys(windows.scales, features)
    unknown = sorted(set(specs) - set(windows.scales))
    if unknown:
        raise KeyError(f"No time scale(s) {unknown} in {windows!r}; available: {list(windows.scales)}")
    blocks, names = [], []
    for scale in windows.scales:
        if scale not in specs:
            continue
        F, cols = compute_features(windows.view(scale), specs[scale], cache)
        blocks.append(F)
        names += [f"{scale}/{c}" if scale else c for c in cols]
    if not blocks:
        raise ValueError("No time scale selected for features")
    return np.hstack(blocks), names
