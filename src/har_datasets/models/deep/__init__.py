"""Deep learning with PyTorch Lightning (requires the ``torch`` extra).

* :mod:`~har_datasets.models.deep.architectures`: FCN, ResNet1D, DeepConvLSTM (``nn.Module``), and ``build_network``,
  which builds them or your own network
* :mod:`~har_datasets.models.deep.data`: ``WindowDataset`` and the ``HARDataModule`` (subject-wise validation)
* :mod:`~har_datasets.models.deep.module`: ``HARClassifierModule``, the ``LightningModule`` (subclass it to change the
  loss or optimiser)
* :mod:`~har_datasets.models.deep.training`: ``fit_module``, the quiet, seeded Lightning training every model here goes
  through (early stopping, best epoch restored, history)
* :mod:`~har_datasets.models.deep.estimator`: ``TorchClassifier``, a scikit-learn adapter around the above that takes
  your own network, module and Trainer settings

Without PyTorch and Lightning, importing this package raises an ``ImportError`` that names the extra to install.
"""

try:
    import lightning  # noqa: F401
    import torch  # noqa: F401
except ImportError as e:  # pragma: no cover - depends on the environment (tested by hiding torch)
    raise ImportError(
        "har_datasets.models.deep needs PyTorch and Lightning, the 'torch' extra: "
        "pip install 'har-datasets[torch]' (or uv sync --extra torch)"
    ) from e

from har_datasets.models.deep.architectures import ARCHITECTURES, FCN, DeepConvLSTM, ResNet1D, build_network
from har_datasets.models.deep.data import HARDataModule, Standardiser, WindowDataset
from har_datasets.models.deep.estimator import TorchClassifier
from har_datasets.models.deep.module import HARClassifierModule
from har_datasets.models.deep.training import Fitted, History, default_accelerator, fit_module

__all__ = [
    "ARCHITECTURES",
    "FCN",
    "DeepConvLSTM",
    "Fitted",
    "HARClassifierModule",
    "HARDataModule",
    "History",
    "ResNet1D",
    "Standardiser",
    "TorchClassifier",
    "WindowDataset",
    "build_network",
    "default_accelerator",
    "fit_module",
]
