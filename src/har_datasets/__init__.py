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
from har_datasets.datasets.base import DatasetBuilder, RawSession
from har_datasets.datasets.registry import get_builder, get_info, list_datasets, load, register
from har_datasets.evaluation import Evaluation, fit_evaluate, fit_evaluate_transfer
from har_datasets.flows import Flow, get_flow
from har_datasets.logging import disable_logging, enable_logging
from har_datasets.transforms import harmonise, make_windows

logger.disable("har_datasets")

try:
    __version__ = version("har-datasets")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

__all__ = [
    "Cache",
    "ChannelSpec",
    "DatasetBuilder",
    "DatasetInfo",
    "Evaluation",
    "Flow",
    "HARDataset",
    "RawSession",
    "RemoteFile",
    "Session",
    "Settings",
    "Windows",
    "concat",
    "data_home",
    "disable_logging",
    "enable_logging",
    "evaluation",
    "features",
    "fit_evaluate",
    "fit_evaluate_transfer",
    "flows",
    "get_builder",
    "get_flow",
    "get_info",
    "get_settings",
    "harmonise",
    "imu",
    "list_datasets",
    "load",
    "make_windows",
    "models",
    "register",
    "results_dir",
    "transforms",
]
