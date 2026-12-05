"""Declarative feature extraction: feature sets as data.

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
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from sklearn.pipeline import FeatureUnion

from har_datasets.features.autoregressive import AutocorrelationFeatures, AutoregressiveFeatures
from har_datasets.features.base import WindowFeatures
from har_datasets.features.complexity import ComplexityFeatures
from har_datasets.features.correlation import CorrelationFeatures
from har_datasets.features.ecdf import ECDFFeatures
from har_datasets.features.emd import EMDFeatures
from har_datasets.features.filterbank import CepstralFeatures, FilterBankFeatures
from har_datasets.features.norms import NormFeatures, SensorNormFeatures
from har_datasets.features.peaks import PeakFeatures
from har_datasets.features.raw import Flatten
from har_datasets.features.spectral import SpectralFeatures
from har_datasets.features.statistical import StatisticalFeatures
from har_datasets.features.temporal import TemporalFeatures
from har_datasets.features.wavelets import WaveletFeatures

#: extractor kind -> class. ``fs`` and ``channel_names`` are injected when the class accepts them.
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
    "correlation": CorrelationFeatures,
    "ecdf": ECDFFeatures,
    "raw": Flatten,
}


class Extractor(BaseModel):
    """One feature extractor: a kind from :data:`EXTRACTORS` and its constructor parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str = Field(description=f"One of {sorted(EXTRACTORS)}")
    params: dict[str, JsonValue] = Field(default_factory=dict)

    def build(self, fs: float | None = None, channel_names: Sequence[str] | None = None) -> WindowFeatures:
        """Instantiate the extractor.

        Raises:
            KeyError: If the kind is unknown.
        """
        try:
            cls = EXTRACTORS[self.kind]
        except KeyError:
            raise KeyError(f"Unknown extractor {self.kind!r}; available: {sorted(EXTRACTORS)}") from None
        accepted = inspect.signature(cls).parameters
        kwargs: dict[str, object] = dict(self.params)
        if "fs" in accepted and "fs" not in kwargs and fs is not None:
            kwargs["fs"] = fs
        if "channel_names" in accepted and "channel_names" not in kwargs:
            kwargs["channel_names"] = list(channel_names) if channel_names is not None else None
        return cls(**kwargs)


class FeatureSet(BaseModel):
    """A union of extractors whose outputs are concatenated column-wise."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    extractors: list[Extractor]

    def build(self, fs: float | None = None, channel_names: Sequence[str] | None = None) -> FeatureUnion:
        """Build an unfitted :class:`~sklearn.pipeline.FeatureUnion` named after each extractor's kind."""
        return FeatureUnion([(e.kind, e.build(fs, channel_names)) for e in self.extractors])


def _set(*kinds: str) -> FeatureSet:
    return FeatureSet(extractors=[Extractor(kind=k) for k in kinds])


#: named feature sets
PRESETS: dict[str, FeatureSet] = {
    # fast, strong default
    "hand_crafted": _set("statistical", "temporal", "spectral", "autoregressive", "autocorrelation", "correlation"),
    # everything except the slow EMD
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
    # one family each
    **{kind: _set(kind) for kind in EXTRACTORS if kind != "sensor_norms"},
}
