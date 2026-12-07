"""Declarative feature extraction: feature sets as data, and named presets.

At the window level, features compose with scikit-learn's own :class:`~sklearn.pipeline.FeatureUnion`
(columns side by side) and :class:`~sklearn.pipeline.Pipeline` (sequential), so there is no bespoke
composition machinery. What this module adds is a serialisable description of such a union, so that a
feature set can live in an experiment config, be logged with results and be rebuilt exactly::

    spec = FeatureSet(
        extractors=[
            Extractor(kind="statistical"),
            Extractor(kind="wavelet", params={"wavelet": "sym5", "level": 4}),
        ]
    )
    union = spec.build(fs=50, channel_names=windows.channel_names)  # an sklearn FeatureUnion

Named, ready-made sets are in :data:`PRESETS` (``hand_crafted``, ``comprehensive``, ``nonlinear``, one per family);
:func:`make_features` builds one.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
)
from sklearn.pipeline import FeatureUnion

from har_datasets.core.fingerprint import fingerprinting
from har_datasets.features.autoregressive import AutocorrelationFeatures, AutoregressiveFeatures
from har_datasets.features.base import WindowFeatures
from har_datasets.features.complexity import COMPLEXITY_FEATURES, ComplexityFeatures
from har_datasets.features.correlation import CorrelationFeatures
from har_datasets.features.ecdf import ECDFFeatures
from har_datasets.features.emd import EMDFeatures
from har_datasets.features.entropy import EntropyFeatures
from har_datasets.features.filterbank import CepstralFeatures, FilterBankFeatures
from har_datasets.features.fluctuation import FluctuationFeatures
from har_datasets.features.norms import NormFeatures, SensorNormFeatures
from har_datasets.features.peaks import PeakFeatures
from har_datasets.features.poincare import PoincareFeatures
from har_datasets.features.raw import Flatten
from har_datasets.features.recurrence import RecurrenceFeatures
from har_datasets.features.spectral import SpectralFeatures
from har_datasets.features.statistical import StatisticalFeatures
from har_datasets.features.symbolic import SymbolicFeatures
from har_datasets.features.temporal import TEMPORAL_FEATURES, TemporalFeatures
from har_datasets.features.waveform import WaveformFeatures
from har_datasets.features.wavelets import WaveletFeatures

#: extractor kind -> class. ``fs`` (required by extractors that measure time or frequency) and ``channel_names`` are
#: injected when the class accepts them.
EXTRACTORS: dict[str, type[WindowFeatures]] = {
    "statistical": StatisticalFeatures,
    "temporal": TemporalFeatures,
    "norms": NormFeatures,
    "sensor_norms": SensorNormFeatures,
    "peaks": PeakFeatures,
    "spectral": SpectralFeatures,
    "filterbank": FilterBankFeatures,
    "cepstral": CepstralFeatures,
    "wavelet": WaveletFeatures,
    "emd": EMDFeatures,
    "autoregressive": AutoregressiveFeatures,
    "autocorrelation": AutocorrelationFeatures,
    "complexity": ComplexityFeatures,
    "waveform": WaveformFeatures,
    "poincare": PoincareFeatures,
    "entropy": EntropyFeatures,
    "fluctuation": FluctuationFeatures,
    "symbolic": SymbolicFeatures,
    "recurrence": RecurrenceFeatures,
    "correlation": CorrelationFeatures,
    "ecdf": ECDFFeatures,
    "raw": Flatten,
}


class Extractor(BaseModel):
    """One feature extractor: a kind from :data:`EXTRACTORS` and its constructor parameters.

    Parameters that change how features are computed but not what they are (the extractor's
    :attr:`~har_datasets.features.base.WindowFeatures.execution_params`, such as EMD's ``n_jobs``) are left out of
    the cache key, so changing them still finds the cached features.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(description=f"One of {sorted(EXTRACTORS)}")
    params: dict[str, JsonValue] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _without_execution_params(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:  # noqa: ANN401 - pydantic's own type
        """In a fingerprint, the parameters without the extractor's execution parameters."""
        data = handler(self)
        cls = EXTRACTORS.get(self.kind)
        if fingerprinting(info) and cls is not None and isinstance(data, dict):
            data["params"] = {k: v for k, v in data["params"].items() if k not in cls.execution_params}
        return data

    def build(self, fs: float | None = None, channel_names: Sequence[str] | None = None) -> WindowFeatures:
        """Instantiate the extractor.

        Args:
            fs: Sampling rate of the windows in Hz, given to extractors that take one (unless in ``params``).
            channel_names: Channel names, for readable feature names.

        Raises:
            KeyError: If the kind is unknown.
            ValueError: If the extractor needs ``fs`` and neither ``fs`` nor ``params`` gives it.
        """
        try:
            cls = EXTRACTORS[self.kind]
        except KeyError:
            raise KeyError(f"Unknown extractor {self.kind!r}; available: {sorted(EXTRACTORS)}") from None
        accepted = inspect.signature(cls).parameters
        kwargs: dict[str, object] = dict(self.params)
        if "fs" in accepted and "fs" not in kwargs:
            if fs is not None:
                kwargs["fs"] = fs
            elif accepted["fs"].default is inspect.Parameter.empty:
                raise ValueError(f"The {self.kind!r} extractor needs the windows' sampling rate: pass fs")
        if "channel_names" in accepted and "channel_names" not in kwargs:
            kwargs["channel_names"] = list(channel_names) if channel_names is not None else None
        return cls(**kwargs)


class FeatureSet(BaseModel):
    """A union of extractors whose outputs are concatenated column-wise."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    extractors: list[Extractor]

    def build(self, fs: float | None = None, channel_names: Sequence[str] | None = None) -> FeatureUnion:
        """Build an unfitted :class:`~sklearn.pipeline.FeatureUnion` named after each extractor's kind.

        Raises:
            ValueError: If an extractor needs ``fs`` (see :meth:`Extractor.build`) and none is given.
        """
        return FeatureUnion([(e.kind, e.build(fs, channel_names)) for e in self.extractors])


#: parameters that keep presets from repeating a column another extractor (or the same one) already gives
_DISTINCT: dict[str, dict[str, JsonValue]] = {
    # waveform_length is mean_abs_diff times (T - 1) / T
    "temporal": {"features": [n for n in TEMPORAL_FEATURES if n != "waveform_length"]},
    # the L2 norm is statistical's rms
    "norms": {"orders": [1, 4, "inf"]},
    # hjorth_activity is statistical's var; petrosian_fd is a function of temporal's slope_sign_change_rate
    "complexity": {"features": [n for n in COMPLEXITY_FEATURES if n not in {"hjorth_activity", "petrosian_fd"}]},
}


def _set(*kinds: str) -> FeatureSet:
    """A preset of several families, each without the columns another family repeats (see ``_DISTINCT``)."""
    return FeatureSet(extractors=[Extractor(kind=k, params=_DISTINCT.get(k, {})) for k in kinds])


#: named feature sets; the multi-family ones leave out columns that repeat another column (or are proportional to
#: it), the single-family ones (``"temporal"``, ...) keep every column of their family
PRESETS: dict[str, FeatureSet] = {
    # fast, strong default
    "hand_crafted": _set("statistical", "temporal", "spectral", "autoregressive", "autocorrelation", "correlation"),
    # the classic families, except the slow EMD
    "comprehensive": _set(
        "statistical",
        "temporal",
        "norms",
        "peaks",
        "spectral",
        "filterbank",
        "cepstral",
        "wavelet",
        "autoregressive",
        "autocorrelation",
        "complexity",
        "correlation",
    ),
    # what heart-rate, EEG and vibration analysis add: shape, return maps, entropy, scaling, symbols, recurrence
    "nonlinear": _set("complexity", "waveform", "poincare", "entropy", "fluctuation", "symbolic", "recurrence"),
    # one family each
    **{kind: FeatureSet(extractors=[Extractor(kind=kind)]) for kind in EXTRACTORS if kind != "sensor_norms"},
}


#: names accepted by :func:`make_features` (the keys of :data:`PRESETS`)
FEATURE_SETS: tuple[str, ...] = tuple(PRESETS)


def preset(name: str) -> FeatureSet:
    """The preset called ``name``.

    Raises:
        KeyError: If there is no such preset (the message lists them).
    """
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"Unknown feature set {name!r}; available: {sorted(PRESETS)}") from None


def make_features(
    name: str | FeatureSet, fs: float | None = None, channel_names: Sequence[str] | None = None
) -> FeatureUnion:
    """Build a feature extractor from a preset name or a :class:`FeatureSet`.

    Args:
        name: A key of :data:`PRESETS` (``hand_crafted``, ``comprehensive``, ``statistical``, ``wavelet``, ...) or a
            :class:`FeatureSet`.
        fs: Sampling rate of the windows in Hz; required when the set has an extractor that measures time or
            frequency (temporal, spectral, peaks, ...).
        channel_names: Optional channel names for readable feature names.

    Returns:
        An unfitted scikit-learn :class:`~sklearn.pipeline.FeatureUnion`.

    Raises:
        KeyError: If ``name`` is unknown.
        ValueError: If an extractor of the set needs ``fs`` and none is given.
    """
    spec = name if isinstance(name, FeatureSet) else preset(name)
    return spec.build(fs, channel_names)
