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
* :mod:`~har_datasets.features.learned`: learned (stateful, fitted per fold) features such as sparse coding
* :mod:`~har_datasets.features.spec`: declarative feature sets (``FeatureSet``) and named presets
* :mod:`~har_datasets.features.compute`: feature matrices for whole window sets, cached by provenance
"""

from har_datasets.features.autoregressive import AutocorrelationFeatures, AutoregressiveFeatures
from har_datasets.features.base import PerChannelFeatures, WindowFeatures, check_windows
from har_datasets.features.complexity import ComplexityFeatures
from har_datasets.features.compute import compute_features, is_stateless
from har_datasets.features.correlation import CorrelationFeatures
from har_datasets.features.ecdf import ECDFFeatures
from har_datasets.features.emd import EMDFeatures
from har_datasets.features.filterbank import CepstralFeatures, FilterBankFeatures
from har_datasets.features.learned import SparseCodingFeatures
from har_datasets.features.norms import NormFeatures, SensorNormFeatures
from har_datasets.features.peaks import PeakFeatures
from har_datasets.features.presets import FEATURE_SETS, make_features
from har_datasets.features.raw import Flatten
from har_datasets.features.spec import EXTRACTORS, PRESETS, Extractor, FeatureSet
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
    "CorrelationFeatures",
    "ECDFFeatures",
    "EMDFeatures",
    "Extractor",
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
    "is_stateless",
    "make_features",
]
