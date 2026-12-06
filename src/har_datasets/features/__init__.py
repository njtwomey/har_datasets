"""Feature extraction from windows, as scikit-learn transformers.

Each module is one family of features; every extractor maps ``(n_windows, n_channels, n_timesteps)`` to a
2D matrix and composes with scikit-learn's ``Pipeline`` / ``FeatureUnion``.

* :mod:`~har_datasets.features.statistical`: distributional statistics (moments, quantiles, entropy)
* :mod:`~har_datasets.features.temporal`: crossings, slope changes, waveform length, runs, trend
* :mod:`~har_datasets.features.norms`: Lp norms over time, vector norms across sensor axes
* :mod:`~har_datasets.features.peaks`: peak counts, heights, prominences, intervals
* :mod:`~har_datasets.features.spectral`: spectral shape and band energies
* :mod:`~har_datasets.features.filterbank`: Butterworth filter banks and cepstral coefficients
* :mod:`~har_datasets.features.wavelets`: discrete wavelet decomposition statistics
* :mod:`~har_datasets.features.emd`: empirical mode decomposition (intrinsic mode functions)
* :mod:`~har_datasets.features.autoregressive`: AR coefficients (Burg / Yule-Walker), autocorrelation
* :mod:`~har_datasets.features.complexity`: Hjorth parameters, permutation entropy, fractal dimensions
* :mod:`~har_datasets.features.correlation`: cross-channel correlation
* :mod:`~har_datasets.features.ecdf`, :mod:`~har_datasets.features.raw`: ECDF and raw representations
* :mod:`~har_datasets.features.learned`: learned (stateful, fitted per fold) features: sparse coding and a
  convolutional autoencoder (the ``torch`` extra, imported only when it is fitted)
* :mod:`~har_datasets.features.spec`: declarative feature sets (``FeatureSet``), named presets and ``make_features``
* :mod:`~har_datasets.features.compute`: feature matrices for whole window sets, computed in parallel and cached by
  provenance (on disk with a ``Cache``, else in memory: ``feature_memory``)
"""

from har_datasets.features.autoregressive import AutocorrelationFeatures, AutoregressiveFeatures
from har_datasets.features.base import PerChannelFeatures, WindowFeatures, check_windows
from har_datasets.features.complexity import ComplexityFeatures
from har_datasets.features.compute import FeatureMemory, compute_features, feature_memory, is_stateless
from har_datasets.features.correlation import CorrelationFeatures
from har_datasets.features.ecdf import ECDFFeatures
from har_datasets.features.emd import EMDFeatures
from har_datasets.features.filterbank import CepstralFeatures, FilterBankFeatures
from har_datasets.features.learned import ConvAutoencoderFeatures, SparseCodingFeatures
from har_datasets.features.norms import NormFeatures, SensorNormFeatures
from har_datasets.features.peaks import PeakFeatures
from har_datasets.features.raw import Flatten
from har_datasets.features.spec import EXTRACTORS, FEATURE_SETS, PRESETS, Extractor, FeatureSet, make_features, preset
from har_datasets.features.spectral import SpectralFeatures
from har_datasets.features.statistical import StatisticalFeatures
from har_datasets.features.temporal import TemporalFeatures
from har_datasets.features.wavelets import WaveletFeatures

__all__ = [
    "EXTRACTORS",
    "FEATURE_SETS",
    "PRESETS",
    "AutocorrelationFeatures",
    "AutoregressiveFeatures",
    "CepstralFeatures",
    "ComplexityFeatures",
    "ConvAutoencoderFeatures",
    "CorrelationFeatures",
    "ECDFFeatures",
    "EMDFeatures",
    "Extractor",
    "FeatureMemory",
    "FeatureSet",
    "FilterBankFeatures",
    "Flatten",
    "NormFeatures",
    "PeakFeatures",
    "PerChannelFeatures",
    "SensorNormFeatures",
    "SparseCodingFeatures",
    "SpectralFeatures",
    "StatisticalFeatures",
    "TemporalFeatures",
    "WaveletFeatures",
    "WindowFeatures",
    "check_windows",
    "compute_features",
    "feature_memory",
    "is_stateless",
    "make_features",
    "preset",
]
