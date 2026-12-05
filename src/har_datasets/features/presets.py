"""Named, ready-made feature sets (see :data:`har_datasets.features.spec.PRESETS`)."""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.pipeline import FeatureUnion

from har_datasets.features.spec import PRESETS, FeatureSet

#: names accepted by :func:`make_features`
FEATURE_SETS: tuple[str, ...] = tuple(PRESETS)


def make_features(
    name: str | FeatureSet, fs: float | None = None, channel_names: Sequence[str] | None = None
) -> FeatureUnion:
    """Build a feature extractor from a preset name or a :class:`FeatureSet`.

    Args:
        name: A key of :data:`~har_datasets.features.spec.PRESETS` (``hand_crafted``, ``comprehensive``,
            ``statistical``, ``wavelet``, ...) or a :class:`FeatureSet`.
        fs: Sampling rate of the windows in Hz (extractors that need it fall back to their default if None).
        channel_names: Optional channel names for readable feature names.

    Returns:
        An unfitted scikit-learn :class:`~sklearn.pipeline.FeatureUnion`.

    Raises:
        KeyError: If ``name`` is unknown.
    """
    if isinstance(name, FeatureSet):
        return name.build(fs, channel_names)
    try:
        spec = PRESETS[name]
    except KeyError:
        raise KeyError(f"Unknown feature set {name!r}; available: {sorted(PRESETS)}") from None
    return spec.build(fs, channel_names)
