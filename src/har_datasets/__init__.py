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

Logging is silent by default; call :func:`enable_logging` to follow progress.
"""

from importlib.metadata import PackageNotFoundError, version

from loguru import logger

from har_datasets import evaluation, features, flows, models, transforms
from har_datasets.core import Cache, ChannelSpec, DatasetInfo, HARDataset, RemoteFile, Session, Windows, concat, imu
from har_datasets.core.config import Settings, data_home, get_settings, results_dir
from har_datasets.core.persistence import load_model, save_model
from har_datasets.core.vocabulary import register_modality, register_site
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

logger.disable("har_datasets")


def __getattr__(name: str) -> object:
    """``hd.viz`` on first use (it needs matplotlib, the ``viz`` extra)."""
    if name == "viz":
        import importlib

        return importlib.import_module("har_datasets.viz")
    raise AttributeError(f"module 'har_datasets' has no attribute {name!r}")


try:
    __version__ = version("har-datasets")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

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
