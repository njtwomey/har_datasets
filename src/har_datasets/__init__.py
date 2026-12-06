"""Standardised wearable human activity recognition (HAR) datasets, preprocessing and benchmarks.

The typical flow::

    import har_datasets as hd
    from har_datasets.flows import Flow, Resample, Select, Window, get_flow

    ds = hd.load("pamap2")  # HARDataset: continuous sessions
    flow = Flow(steps=[Select(sites=["wrist"]), Resample(fs=50)], window=Window(size=2.56, step=1.28))
    windows = flow(ds)  # Windows: X (n, channels, time), y, subjects
    model = make_pipeline(hd.features.StatisticalFeatures(), RandomForestClassifier())  # any sklearn estimator
    result = hd.fit_evaluate(windows, model, strategy="loso")  # subject-wise evaluation
    print(result.summary())

Importing the package is cheap: the subpackages (``hd.flows``, ``hd.features``, ...) and the names below load on
first use, so a script pays only for what it uses (``hd.viz`` needs matplotlib, the ``viz`` extra).

Logging is silent by default; call :func:`enable_logging` to follow progress.
"""

from typing import TYPE_CHECKING

from loguru import logger

from har_datasets.core.lazy import export_names, load_export

if TYPE_CHECKING:
    from har_datasets import evaluation, features, flows, models, transforms
    from har_datasets.core.cache import Cache
    from har_datasets.core.config import Settings, data_home, get_settings, results_dir
    from har_datasets.core.dataset import HARDataset, Session, concat
    from har_datasets.core.info import ChannelSpec, DatasetInfo, RemoteFile, imu
    from har_datasets.core.persistence import load_model, save_model
    from har_datasets.core.vocabulary import register_modality, register_site
    from har_datasets.core.windows import Windows
    from har_datasets.datasets.base import DatasetBuilder, RawSession
    from har_datasets.datasets.registry import get_builder, get_info, list_datasets, load, register
    from har_datasets.evaluation import (
        Comparison,
        Evaluation,
        Fitted,
        FoldFeatures,
        Folds,
        compare,
        fit,
        fit_evaluate,
        fit_evaluate_tasks,
        fit_evaluate_transfer,
        fit_features,
    )
    from har_datasets.flows import Flow, Pool, get_flow
    from har_datasets.logging import disable_logging, enable_logging
    from har_datasets.transforms import harmonise, make_multiscale_windows, make_windows

    __version__: str

logger.disable("har_datasets")

#: exported name -> the module that defines it (or re-exports it); subpackages load as attributes on first use too
_EXPORTS = {
    "__version__": "har_datasets.core.fingerprint:PACKAGE_VERSION",
    "Cache": "har_datasets.core.cache",
    "ChannelSpec": "har_datasets.core.info",
    "DatasetInfo": "har_datasets.core.info",
    "HARDataset": "har_datasets.core.dataset",
    "RemoteFile": "har_datasets.core.info",
    "Session": "har_datasets.core.dataset",
    "Settings": "har_datasets.core.config",
    "Windows": "har_datasets.core.windows",
    "concat": "har_datasets.core.dataset",
    "data_home": "har_datasets.core.config",
    "get_settings": "har_datasets.core.config",
    "imu": "har_datasets.core.info",
    "load_model": "har_datasets.core.persistence",
    "register_modality": "har_datasets.core.vocabulary",
    "register_site": "har_datasets.core.vocabulary",
    "results_dir": "har_datasets.core.config",
    "save_model": "har_datasets.core.persistence",
    "DatasetBuilder": "har_datasets.datasets.base",
    "RawSession": "har_datasets.datasets.base",
    "get_builder": "har_datasets.datasets.registry",
    "get_info": "har_datasets.datasets.registry",
    "list_datasets": "har_datasets.datasets.registry",
    "load": "har_datasets.datasets.registry",
    "register": "har_datasets.datasets.registry",
    "Comparison": "har_datasets.evaluation",
    "Evaluation": "har_datasets.evaluation",
    "Fitted": "har_datasets.evaluation",
    "FoldFeatures": "har_datasets.evaluation",
    "Folds": "har_datasets.evaluation",
    "compare": "har_datasets.evaluation",
    "fit": "har_datasets.evaluation",
    "fit_evaluate": "har_datasets.evaluation",
    "fit_evaluate_tasks": "har_datasets.evaluation",
    "fit_evaluate_transfer": "har_datasets.evaluation",
    "fit_features": "har_datasets.evaluation",
    "Flow": "har_datasets.flows",
    "Pool": "har_datasets.flows",
    "get_flow": "har_datasets.flows",
    "disable_logging": "har_datasets.logging",
    "enable_logging": "har_datasets.logging",
    "harmonise": "har_datasets.transforms",
    "make_multiscale_windows": "har_datasets.transforms",
    "make_windows": "har_datasets.transforms",
}


def __getattr__(name: str) -> object:
    """Import an exported name or a subpackage (``hd.flows``, ``hd.viz``, ...) on first use."""
    return load_export(__name__, name, _EXPORTS)


def __dir__() -> list[str]:
    """Every export and subpackage, loaded or not."""
    return export_names(__name__, _EXPORTS)


__all__ = [
    "Cache",
    "ChannelSpec",
    "Comparison",
    "DatasetBuilder",
    "DatasetInfo",
    "Evaluation",
    "Fitted",
    "Flow",
    "FoldFeatures",
    "Folds",
    "HARDataset",
    "Pool",
    "RawSession",
    "RemoteFile",
    "Session",
    "Settings",
    "Windows",
    "compare",
    "concat",
    "data_home",
    "disable_logging",
    "enable_logging",
    "evaluation",
    "features",
    "fit",
    "fit_evaluate",
    "fit_evaluate_tasks",
    "fit_evaluate_transfer",
    "fit_features",
    "flows",
    "get_builder",
    "get_flow",
    "get_info",
    "get_settings",
    "harmonise",
    "imu",
    "list_datasets",
    "load",
    "load_model",
    "make_multiscale_windows",
    "make_windows",
    "models",
    "register",
    "register_modality",
    "register_site",
    "results_dir",
    "save_model",
    "transforms",
]
